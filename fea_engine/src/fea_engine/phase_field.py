# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture: coupled displacement / damage-field finite element
for 2-D plane strain (and plane stress with the unsplit energy), on Tri3 or
Quad4 meshes, with AT1 / AT2 / PF-CZM (Wu) local energies, history-field or
bound-constrained irreversibility, and energy splits (``none``, ``amor``,
``spectral`` and, for any elastic symmetry, ``he``).

Total energy::

    Psi(u, d) = int  g(d) psi_plus(eps) + psi_minus(eps)
                   + (Gc / c_w) ( w(d)/l + l |grad d|^2 )  dV

``AT2``: w = d^2, c_w = 2.   ``AT1``: w = d, c_w = 8/3 (elastic threshold
``H >= 3 Gc / (16 l)``).   ``PFCZM``: w = 2d - d^2, c_w = pi and the rational
degradation g = (1-d)^2 / ((1-d)^2 + a1 d (1 + a2 d)) (Wu 2017), whose
softening law is set by the tensile strength ``ft`` (``a1 = 4 E l / (pi Gc)
* Gc/(...)`` -- see :class:`PhaseFieldFE`).

Solvers (``PhaseFieldFE.step``): ``"staggered"`` alternate minimisation with an
energy-based stopping rule, and ``"monolithic"`` Newton on (u, d) with an
active-set treatment of the bound ``d >= d_prev`` and an energy line search.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (AT2).
- Pham, Amor, Marigo & Maurini (2011) Int. J. Damage Mech. 20:618 (AT1).
- Miehe, Hofacker & Welschinger (2010) CMAME 199:2765 (history field,
  spectral split).  Miehe, Welschinger & Hofacker (2010) IJNME 83:1273.
- Amor, Marigo & Maurini (2009) J. Mech. Phys. Solids 57:1209 (vol-dev split).
- Wu (2017) J. Mech. Phys. Solids 103:72 (PF-CZM).
- He & Shao (2019) J. Appl. Mech. 86:041005 (split for anisotropic elasticity).
- Teichtmeister, Kienle, Aldakheel & Keip (2017) Int. J. Non-Linear Mech. 97:1
  (structural tensor in the crack density).
- Gerasimov & Lorenzis (2016) CMAME 312:276 (monolithic Newton, bounds).
- Hintermueller, Ito & Kunisch (2002) SIAM J. Optim. 13:865 (primal-dual
  active set).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import _sparse_direct

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["PhaseFieldFE", "solve_bounded_spd", "run_displacement_control",
           "analytic_homogeneous_response"]


# --------------------------------------------------------------------------
# bound-constrained SPD solve (primal-dual active set)
# --------------------------------------------------------------------------
def solve_bounded_spd(A, b, lb, x0=None, fixed=None, fixed_vals=None,
                      max_iter=60, solve=None):
    """Minimise ``0.5 x'Ax - b'x`` subject to ``x >= lb`` (A sparse SPD).

    Primal-dual active set (Hintermueller-Ito-Kunisch 2002).  ``fixed``
    (index array) pins entries to ``fixed_vals``.  Returns ``(x, n_iter)``.
    ``solve(A, b)``: linear solver to use instead of the direct one.
    The dense LCP routines in ``contact_solvers`` were not reused: they are
    O(n^3) and the damage system is large and sparse.
    """
    A = sp.csr_matrix(A)
    n = len(b)
    lb = np.asarray(lb, float).copy()
    pin = np.zeros(n, bool)
    if fixed is not None and len(fixed):
        pin[np.asarray(fixed)] = True
        lb[pin] = np.asarray(fixed_vals, float)
    x = np.maximum(np.zeros(n) if x0 is None else np.asarray(x0, float), lb)
    c = float(A.diagonal().mean()) or 1.0
    prev = None
    for it in range(max_iter):
        lam = A @ x - b
        act = (lam + c * (lb - x) > 0) | pin
        if prev is not None and np.array_equal(act, prev):
            return x, it
        xn = x.copy()
        xn[act] = lb[act]
        I = np.flatnonzero(~act)
        if I.size:
            A_II = A[I][:, I]
            rhs = b[I] - A[I][:, np.flatnonzero(act)] @ lb[act]
            xn[I] = (_sparse_direct.solve if solve is None else solve)(A_II, rhs)
        x, prev = xn, act
    return np.maximum(x, lb), max_iter


# --------------------------------------------------------------------------
class PhaseFieldFE:
    """Coupled displacement / damage finite-element model.

    Parameters
    ----------
    nodes (N,2), elements (E,3|4) -- Tri3 or Quad4 (counter-clockwise).
    E, nu, Gc, ell : material and internal length.
    model : ``"AT1" | "AT2" | "PFCZM"``.
    split : ``"none" | "amor" | "spectral" | "he" | "stress"`` (``amor`` and ``spectral`` need plane strain).
    plane : ``"strain" | "stress"`` (stress only with ``split="none"``, ``"he"`` or ``"stress"``).
    irreversibility : ``"history"`` (H = max psi_plus) or ``"bound"``
        (``d >= d_prev`` as a bound constraint).
    k : residual stiffness ``g = (1-d)^2 + k``.
    C : elastic stiffness replacing ``E, nu`` (which are then not used): 3x3 for ``(xx, yy, xy)`` or 4x4 for ``(xx, yy, zz, xy)``, with
        engineering shear strain.  Needs ``split="none"`` or ``"he"``.  See
        ``phase_field_anisotropic.orthotropic_stiffness``.
    A : symmetric positive definite 2x2 tensor in the gradient term,
        ``l grad d . A . grad d``: a crack with unit normal ``n`` then costs
        ``Gc sqrt(n.A.n)`` per area.  See ``phase_field_anisotropic.fibre_tensor``.
    ft : tensile strength (PF-CZM only; ``a1`` follows from Wu 2017 eq. for
        the linear softening law, ``a2 = -0.5`` , ``p = 2``).
    """

    def __init__(self, nodes, elements, E, nu, Gc, ell, model="AT2",
                 split="spectral", plane="strain", irreversibility="history",
                 k=1e-8, thickness=1.0, ft=None, GIIc_ratio=None, equiv="rankine", rho_c=None,
                 C=None, A=None):
        self._ctor = dict(E=E, nu=nu, Gc=Gc, ell=ell, model=model, split=split,
                          plane=plane, irreversibility=irreversibility, k=k,
                          thickness=thickness, ft=ft, GIIc_ratio=GIIc_ratio, equiv=equiv, rho_c=rho_c, C=C, A=A)
        if GIIc_ratio is not None and (float(GIIc_ratio) <= 0 or split == "stress"):
            raise ValueError("GIIc_ratio must be positive and is not combined with split='stress'")
        self.GIIc_ratio = None if GIIc_ratio is None else float(GIIc_ratio)
        self._contact = None                             # crack-face contact, see set_contact()
        if equiv not in ("rankine", "mises"):
            raise ValueError("equiv must be 'rankine' or 'mises'")
        if equiv == "mises" and (split != "stress" or rho_c is None or float(rho_c) <= 1.0):
            raise ValueError("equiv='mises' needs split='stress' and rho_c = fc/ft > 1")
        self.equiv = equiv
        self.rho_c = None if rho_c is None else float(rho_c)
        self.nodes = np.asarray(nodes, float)
        self.elems = np.asarray(elements, int)
        self.nn = len(self.nodes)
        self.ne, self.npe = self.elems.shape
        if self.npe not in (3, 4):
            raise ValueError("elements must be Tri3 or Quad4")
        Gc_arr = np.asarray(Gc, float)
        self._Gc_input = Gc_arr
        self.E, self.nu, self.Gc, self.ell = float(E), float(nu), float(Gc_arr.min()), float(ell)
        self.model = model.upper()
        if self.model not in ("AT1", "AT2", "PFCZM"):
            raise ValueError("model must be AT1, AT2 or PFCZM")
        self.split = split
        self.plane = plane
        if split not in ("none", "amor", "spectral", "stress", "he"):
            raise ValueError("split must be none, amor, spectral, stress or he")
        if plane not in ("strain", "stress"):
            raise ValueError("plane must be 'strain' or 'stress'")
        if plane == "stress" and split not in ("none", "stress", "he"):
            raise NotImplementedError(
                "energy splits are implemented for plane strain only; "
                "use split='none', 'he' (or 'stress') for plane stress")
        if C is not None and (split not in ("none", "he") or self.model == "PFCZM" or GIIc_ratio is not None):
            raise ValueError("a stiffness C needs split='none' or 'he', model AT1 or AT2, and no GIIc_ratio")
        if irreversibility not in ("history", "bound"):
            raise ValueError("irreversibility must be 'history' or 'bound'")
        self.irrev = irreversibility
        self.k = float(k)
        self.t = float(thickness)
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.mu = E / (2 * (1 + nu))
        if plane == "strain":
            l, m = self.lam, self.mu
            self.C = np.array([[l + 2 * m, l, 0], [l, l + 2 * m, 0], [0, 0, m]])
        else:
            f = E / (1 - nu ** 2)
            self.C = f * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        self._set_stiffness(C)
        self.A = None if A is None else np.array(A, float)
        if self.A is not None and (self.A.shape != (2, 2) or not np.allclose(self.A, self.A.T)
                                   or np.linalg.eigvalsh(self.A)[0] <= 0):
            raise ValueError("A must be a symmetric positive definite 2x2 matrix")
        # local energy parameters
        if self.model == "AT2":
            self.cw = 2.0
        elif self.model == "AT1":
            self.cw = 8.0 / 3.0
        else:
            self.cw = np.pi
            if ft is None:
                raise ValueError("PFCZM requires the tensile strength ft")
            self.ft = float(ft)
            Ep = self.C[0, 0] if (plane == "strain" and split != "stress") else E
            # Wu (2017): a1 = 4 E Gc /(pi l ft^2); linear softening a2=-1/2
            # With an element-wise Gc, ``ft`` is the strength where Gc is smallest and
            # a1 is kept uniform (strength ~ sqrt(Gc) elsewhere: ft_e = ft sqrt(Gc_e/Gc_min)).
            self.a1 = 4.0 * Ep * float(Gc_arr.min()) / (np.pi * ell * self.ft ** 2)
            self.a2 = -0.5
        self._precompute()
        if Gc_arr.ndim == 0:
            self.Gq = np.full((self.ne, self.ng), float(Gc_arr))
        elif Gc_arr.shape == (self.ne,):
            self.Gq = np.repeat(Gc_arr[:, None], self.ng, axis=1)
        else:
            raise ValueError("Gc must be a scalar or one value per element")
        self.U = np.zeros(2 * self.nn)
        self.d = np.zeros(self.nn)
        self.d_prev = np.zeros(self.nn)
        self.H = np.zeros((self.ne, self.ng))

    # ------------------------------------------------------------------
    def _set_stiffness(self, C):
        """In-plane stiffness ``self.C`` and, for ``split="he"``, the root ``self._R`` of the stiffness.

        The split works on the largest strain space available: with the thickness direction in plane strain
        (4x4 stiffness or isotropic material), in-plane otherwise (plane stress, or a 3x3 stiffness)."""
        full = None
        if C is None:
            if self.plane == "strain":
                l, m = self.lam, self.mu
                full = np.array([[l + 2 * m, l, l, 0], [l, l + 2 * m, l, 0], [l, l, l + 2 * m, 0], [0, 0, 0, m]], float)
        else:
            C = np.array(C, float)
            if C.shape not in ((3, 3), (4, 4)) or not np.allclose(C, C.T) or np.linalg.eigvalsh(C)[0] <= 0:
                raise ValueError("C must be a symmetric positive definite 3x3 or 4x4 matrix")
            if C.shape == (4, 4):
                full = C if self.plane == "strain" else None
                k = [0, 1, 3]
                self.C = C[np.ix_(k, k)] - (0.0 if self.plane == "strain" else np.outer(C[k, 2], C[2, k]) / C[2, 2])
            else:
                self.C = C
        if self.split == "he":
            K = self.C if full is None else full                      # engineering -> orthonormal (Kelvin) components
            v = np.r_[np.ones(len(K) - 1), np.sqrt(2.0)]
            w, Q = np.linalg.eigh(K * np.outer(v, v))
            root = (Q * np.sqrt(w)) @ Q.T
            self._R = (root / v)[:, [0, 1, len(K) - 1]]                 # root of C acting on (eps_xx, eps_yy, gamma_xy)

    def _split_he(self, eps):
        """He & Shao (2019): positive and negative parts of ``C^(1/2) : eps``, which are orthogonal, so that both
        energies and stresses add up for any elastic symmetry."""
        R, h = self._R, np.sqrt(0.5)
        e = eps @ R.T
        a, dd, ex = 0.5 * (e[:, 0] + e[:, 1]), 0.5 * (e[:, 0] - e[:, 1]), h * e[:, -1]
        r = np.hypot(dd, ex)
        phi = 0.5 * np.arctan2(ex, dd)
        c, s = np.cos(phi), np.sin(phi)
        e1, e2 = a + r, a - r
        p1, p2 = np.maximum(e1, 0.0), np.maximum(e2, 0.0)
        near = r < 1e-14 * (1e-300 + np.abs(a))
        th = np.where(near, (a > 0).astype(float), (p1 - p2) / np.where(near, 1.0, 2 * r))
        n = np.zeros((3, len(eps), len(R)))                            # orthonormal eigen-directions of the projection
        n[0][:, [0, 1, -1]] = np.stack([c * c, s * s, 2 * h * c * s], 1)
        n[1][:, [0, 1, -1]] = np.stack([s * s, c * c, -2 * h * c * s], 1)
        n[2][:, [0, 1, -1]] = np.stack([-2 * h * c * s, 2 * h * c * s, c * c - s * s], 1)
        ep = p1[:, None] * n[0] + p2[:, None] * n[1]
        wt = np.stack([(e1 > 0).astype(float), (e2 > 0).astype(float), th])
        nR = n @ R
        Cp = np.einsum("kn,kni,knj->nij", wt, nR, nR)
        if len(R) == 4:                                                # thickness direction is principal
            z = np.maximum(e[:, 2], 0.0)
            ep[:, 2] = z
            Cp = Cp + (e[:, 2] > 0)[:, None, None] * np.outer(R[2], R[2])
        return 0.5 * np.sum(ep ** 2, axis=1), ep @ R, Cp

    # ------------------------------------------------------------------
    def _precompute(self):
        if self.npe == 4:
            g = 1 / np.sqrt(3)
            gp = np.array([[-g, -g], [g, -g], [g, g], [-g, g]])
            wq = np.ones(4)
            sx = np.array([-1, 1, 1, -1.0]); sy = np.array([-1, -1, 1, 1.0])
            Nq = 0.25 * (1 + np.outer(gp[:, 0], sx)) * (1 + np.outer(gp[:, 1], sy))
            dN = np.zeros((4, 2, 4))
            dN[:, 0, :] = 0.25 * sx * (1 + np.outer(gp[:, 1], sy))
            dN[:, 1, :] = 0.25 * sy * (1 + np.outer(gp[:, 0], sx))
        else:
            gp = np.array([[1 / 3, 1 / 3]]); wq = np.array([0.5])
            Nq = np.array([[1 / 3, 1 / 3, 1 / 3]])
            dN = np.zeros((1, 2, 3))
            dN[0] = np.array([[-1, 1, 0], [-1, 0, 1.0]])
        self.ng = len(wq)
        self.Nq = Nq
        X = self.nodes[self.elems]                      # (E,npe,2)
        J = np.einsum("qkn,enj->eqkj", dN, X)           # (E,q,2,2)
        detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        if np.any(detJ <= 0):
            raise ValueError("non-positive element Jacobian (check ordering)")
        Jinv = np.empty_like(J)
        Jinv[..., 0, 0] = J[..., 1, 1] / detJ[..., None, None][..., 0, 0]
        Jinv[..., 1, 1] = J[..., 0, 0] / detJ[..., None, None][..., 0, 0]
        Jinv[..., 0, 1] = -J[..., 0, 1] / detJ[..., None, None][..., 0, 0]
        Jinv[..., 1, 0] = -J[..., 1, 0] / detJ[..., None, None][..., 0, 0]
        self.G = np.einsum("eqkj,qjn->eqkn", Jinv, dN)  # (E,q,2,npe) dN/dx
        self.detw = detJ * wq[None, :] * self.t
        npe = self.npe
        B = np.zeros((self.ne, self.ng, 3, 2 * npe))
        B[:, :, 0, 0::2] = self.G[:, :, 0, :]
        B[:, :, 1, 1::2] = self.G[:, :, 1, :]
        B[:, :, 2, 0::2] = self.G[:, :, 1, :]
        B[:, :, 2, 1::2] = self.G[:, :, 0, :]
        self.B = B
        self.edofs_u = np.stack([2 * self.elems, 2 * self.elems + 1],
                                axis=2).reshape(self.ne, 2 * npe)
        I = self.edofs_u[:, :, None] * np.ones((1, 1, 2 * npe), int)
        J_ = self.edofs_u[:, None, :] * np.ones((1, 2 * npe, 1), int)
        self._Iu, self._Ju = I.ravel(), J_.ravel()
        In = self.elems[:, :, None] * np.ones((1, 1, npe), int)
        Jn = self.elems[:, None, :] * np.ones((1, npe, 1), int)
        self._Id, self._Jd = In.ravel(), Jn.ravel()
        self._build_operators()

    def _build_operators(self):
        """Sparse Gauss-point operators (strain, damage value, damage gradient) and their transposes."""
        ne, ng, npe, nq = self.ne, self.ng, self.npe, self.ne * self.ng
        q = np.arange(nq).reshape(ne, ng)
        cu = np.broadcast_to(self.edofs_u[:, None, None, :], (ne, ng, 3, 2 * npe))
        ru = np.broadcast_to((3 * q[:, :, None] + np.arange(3))[:, :, :, None], cu.shape)
        self._opB = sp.csr_matrix((self.B.ravel(), (ru.ravel(), cu.ravel())), shape=(3 * nq, 2 * self.nn))
        cn = np.broadcast_to(self.elems[:, None, :], (ne, ng, npe))
        rn = np.broadcast_to(q[:, :, None], cn.shape)
        self._opN = sp.csr_matrix((np.broadcast_to(self.Nq, cn.shape).ravel(), (rn.ravel(), cn.ravel())), shape=(nq, self.nn))
        cg = np.broadcast_to(self.elems[:, None, None, :], (ne, ng, 2, npe))
        rg = np.broadcast_to((2 * q[:, :, None] + np.arange(2))[:, :, :, None], cg.shape)
        self._opG = sp.csr_matrix((self.G.ravel(), (rg.ravel(), cg.ravel())), shape=(2 * nq, self.nn))
        self._opBT, self._opNT, self._opGT = (o.T.tocsr() for o in (self._opB, self._opN, self._opG))
        w = self.detw.ravel()
        self._w3, self._w2 = np.repeat(w, 3), np.repeat(w, 2)
        self._NN = np.einsum("qi,qj->qij", self.Nq, self.Nq).reshape(ng, -1)
        self._GG = np.einsum("eqki,eqkj->eqij", self.G, self._flux(self.G.swapaxes(2, 3)).swapaxes(2, 3), optimize=True)

    def _Ke_u(self, C):
        """Element stiffness from Gauss-point moduli ``C (ne, ng, 3, 3)``."""
        CB = np.matmul(C * self.detw[:, :, None, None], self.B)
        n = 2 * self.npe
        return np.matmul(self.B.reshape(self.ne, -1, n).transpose(0, 2, 1), CB.reshape(self.ne, -1, n))

    def _Ke_d(self, react, lap):
        """Element damage matrix ``int react N'N + lap grad N' grad N``."""
        a = ((react * self.detw) @ self._NN).reshape(self.ne, self.npe, self.npe)
        lap = np.broadcast_to(lap, self.detw.shape) * self.detw
        return a + np.einsum("eq,eqij->eij", lap, self._GG)

    # ------------------------------------------------------------------
    # energy splits
    # ------------------------------------------------------------------
    def split_state(self, eps):
        """eps (n,3) engineering strain -> (psi+, psi-, sig+, sig-, C+, C-)."""
        C = self.C
        n = eps.shape[0]
        sig = eps @ C.T
        psi = 0.5 * np.einsum("ni,ni->n", eps, sig)
        if self.split in ("none", "stress"):
            z = np.zeros(n)
            return psi, z, sig, np.zeros_like(sig), np.broadcast_to(C, (n, 3, 3)), \
                np.zeros((n, 3, 3))
        if self.split == "he":
            psip, sigp, Cp = self._split_he(eps)
            return psip, np.maximum(psi - psip, 0.0), sigp, sig - sigp, Cp, C - Cp
        lam, mu = self.lam, self.mu
        tr = eps[:, 0] + eps[:, 1]
        m = np.array([1.0, 1.0, 0.0])
        mm = np.outer(m, m)
        if self.split == "amor":
            kap = lam + 2 * mu / 3
            trp, trm = np.maximum(tr, 0), np.minimum(tr, 0)
            Q = np.diag([1.0, 1.0, 0.5]) - mm / 3
            Qe = eps @ Q.T
            psip = 0.5 * kap * trp ** 2 + mu * (eps[:, 0] * Qe[:, 0] + eps[:, 1] * Qe[:, 1] + eps[:, 2] * Qe[:, 2])
            sigp = kap * trp[:, None] * m + 2 * mu * Qe
            Hp = (tr > 0).astype(float)
            Cp = kap * Hp[:, None, None] * mm + 2 * mu * Q
            Cm = kap * (1 - Hp)[:, None, None] * mm
            return psip, psi - psip, sigp, sig - sigp, Cp, Cm
        # spectral (Miehe), plane strain with eps_zz = 0
        a = 0.5 * (eps[:, 0] + eps[:, 1])
        dd = 0.5 * (eps[:, 0] - eps[:, 1])
        ex = 0.5 * eps[:, 2]
        r = np.hypot(dd, ex)
        e1, e2 = a + r, a - r
        phi = 0.5 * np.arctan2(ex, dd)
        c, s = np.cos(phi), np.sin(phi)
        e1p, e2p = np.maximum(e1, 0), np.maximum(e2, 0)
        trp = np.maximum(tr, 0)
        psip = 0.5 * lam * trp ** 2 + mu * (e1p ** 2 + e2p ** 2)
        epv = np.stack([e1p * c * c + e2p * s * s, e1p * s * s + e2p * c * c,
                        (e1p - e2p) * c * s], axis=1)
        sigp = lam * trp[:, None] * m + 2 * mu * epv
        H1, H2 = (e1 > 0).astype(float), (e2 > 0).astype(float)
        gap = e1 - e2
        small = np.abs(gap) < 1e-12 * (1 + np.abs(a))
        theta = np.where(small, (a > 0).astype(float),
                         (e1p - e2p) / np.where(small, 1.0, gap))
        v1 = np.stack([c * c, s * s, c * s], axis=1)
        v2 = np.stack([s * s, c * c, -c * s], axis=1)
        v12 = np.stack([-2 * c * s, 2 * c * s, c * c - s * s], axis=1)
        r12 = np.stack([-c * s, c * s, 0.5 * (c * c - s * s)], axis=1)
        P =(H1[:, None, None] * v1[:, :, None] * v1[:, None, :]
             + H2[:, None, None] * v2[:, :, None] * v2[:, None, :]
             + theta[:, None, None] * v12[:, :, None] * r12[:, None, :])
        Hp = (tr > 0).astype(float)
        Cp = lam * Hp[:, None, None] * mm + 2 * mu * P
        return psip, psi - psip, sigp, sig - sigp, Cp, C - Cp

    # ------------------------------------------------------------------
    # degradation / local energy
    # ------------------------------------------------------------------
    def _g(self, d):
        if self.model == "PFCZM":
            q = (1 - d) ** 2
            return q / (q + self.a1 * d * (1 + self.a2 * d)) + self.k
        return (1 - d) ** 2 + self.k

    def _dg(self, d):
        if self.model == "PFCZM":
            q = (1 - d) ** 2
            P = self.a1 * d * (1 + self.a2 * d)
            dq = -2 * (1 - d)
            dP = self.a1 * (1 + 2 * self.a2 * d)
            return (dq * (q + P) - q * (dq + dP)) / (q + P) ** 2
        return -2 * (1 - d)

    def _ddg(self, d, h=1e-6):
        if self.model == "PFCZM":
            return (self._dg(d + h) - self._dg(d - h)) / (2 * h)
        return 2.0 * np.ones_like(d)

    def _w(self, d):
        if self.model == "AT1":
            return d
        if self.model == "AT2":
            return d * d
        return 2 * d - d * d

    def _dw(self, d):
        if self.model == "AT1":
            return np.ones_like(d)
        if self.model == "AT2":
            return 2 * d
        return 2 - 2 * d

    def _ddw(self, d):
        if self.model == "PFCZM":
            return -2.0 * np.ones_like(d)
        if self.model == "AT2":
            return 2.0 * np.ones_like(d)
        return np.zeros_like(d)

    # ------------------------------------------------------------------
    # fields at Gauss points
    # ------------------------------------------------------------------
    def _eps(self, U):
        return (self._opB @ U).reshape(-1, 3)

    def _dgp(self, d):
        return (self._opN @ d).reshape(self.ne, self.ng)

    def _gradd(self, d):
        return (self._opG @ d).reshape(self.ne, self.ng, 2)

    def _flux(self, g):
        """``A . g`` for vectors ``g`` in the last axis (``g`` itself without a structural tensor)."""
        return g if self.A is None else g @ self.A

    def driving_force(self, eps):
        """Crack driving force per Gauss point. For the energy splits it is psi_plus; for
        ``split="stress"`` (Wu 2017-type, Rankine) it is <sigma_max>_+^2 / (2 E) with sigma_max the largest
        principal stress of the undegraded stress (in-plane principal stresses and sigma_zz). The stress
        split degrades the whole stress (sigma = g C eps) and is NOT variational: use it with the staggered
        and the explicit dynamic drivers, not with the monolithic solver."""
        if self.split != "stress":
            psip = self.split_state(eps)[0]
            if self.GIIc_ratio is None:
                return psip
            # mixed-mode driving force (Zhang et al. 2017; Wu et al. 2019 eqs. 86-88):
            # volumetric tension counts as mode I, the remainder as mode II,
            # weighted G_Ic / G_IIc = 1 / GIIc_ratio.  Not variational.
            tr = eps[:, 0] + eps[:, 1]
            if self.split == "amor":
                kap = self.lam + 2 * self.mu / 3
                psi_I = 0.5 * kap * np.maximum(tr, 0.0) ** 2
            elif self.split == "none":
                psi_I = 0.5 * self.lam * tr ** 2
            else:
                psi_I = 0.5 * self.lam * np.maximum(tr, 0.0) ** 2
            psi_I = np.minimum(psi_I, psip)
            return psi_I + (psip - psi_I) / self.GIIc_ratio
        sig = eps @ self.C.T
        a = 0.5 * (sig[:, 0] + sig[:, 1])
        r = np.hypot(0.5 * (sig[:, 0] - sig[:, 1]), sig[:, 2])
        szz = self.nu * (sig[:, 0] + sig[:, 1]) if self.plane == "strain" else np.zeros(len(sig))
        smax = np.maximum(a + r, szz)
        if self.equiv == "mises":
            # modified von Mises equivalent stress (Wu, Huang & Nguyen 2020, eq. 2.1):
            #   s_eq = [ (rho-1) I1 + sqrt((rho-1)^2 I1^2 + 12 rho J2) ] / (2 rho),  rho = fc/ft
            rho = self.rho_c
            sxx, syy, txy = sig[:, 0], sig[:, 1], sig[:, 2]
            szz_ = szz
            I1 = sxx + syy + szz_
            J2 = (((sxx - syy) ** 2 + (syy - szz_) ** 2 + (szz_ - sxx) ** 2) / 6.0 + txy ** 2)
            seq = ((rho - 1.0) * I1 + np.sqrt((rho - 1.0) ** 2 * I1 ** 2 + 12.0 * rho * J2)) / (2.0 * rho)
            return np.maximum(seq, 0.0) ** 2 / (2.0 * self.E)
        return np.maximum(smax, 0.0) ** 2 / (2.0 * self.E)

    def psi_plus(self, U):
        return self.driving_force(self._eps(U)).reshape(self.ne, self.ng)

    # ------------------------------------------------------------------
    # assembly: displacement
    # ------------------------------------------------------------------
    def use_assumed_shear(self):
        """Replace gamma_xy in every element by its element average (Quad4).

        Fully integrated Quad4 elements lock in bending: a beam of thickness H
        meshed with elements of length dx is too stiff by about
        ``(G/E)(dx/H)^2``, however fine the mesh is through the thickness.
        Averaging the shear strain removes this for rectangular elements."""
        g = np.einsum("eqi,eq->ei", self.B[:, :, 2, :], self.detw) / self.detw.sum(axis=1)[:, None]
        self.B = self.B.copy()
        self.B[:, :, 2, :] = g[:, None, :]
        self._build_operators()

    def set_contact(self, upper, lower, weights, kn, smooth=1e-6):
        """Frictionless unilateral contact between horizontal crack faces.

        Node ``upper[i]`` may not move below node ``lower[i]``: penalty energy
        ``1/2 kn w_i <uy_lower - uy_upper>_+^2`` with tributary length ``w_i``
        and ``kn`` in stress per length.  Small-sliding (fixed node pairs).
        The pressure starts quadratically over the penetration ``smooth`` (a
        length), which stops nodes at zero pressure from switching on and off."""
        self._contact_smooth = float(smooth)
        self._contact = (2 * np.asarray(upper, int) + 1, 2 * np.asarray(lower, int) + 1,
                         float(kn) * np.asarray(weights, float))

    def _contact_terms(self, U, want_K=True):
        """(energy, internal force, tangent) of the crack-face contact."""
        iu, il, k = self._contact
        pen = U[il] - U[iu]
        s = self._contact_smooth
        pp = np.maximum(pen, 0.0)
        low = pp < s
        t = k * np.where(low, 0.5 * pp ** 2 / s, pp - 0.5 * s)
        E = float(np.sum(k * np.where(low, pp ** 3 / (6 * s), 0.5 * pp ** 2 - 0.5 * s * pp + s ** 2 / 6)))
        f = np.bincount(np.r_[il, iu], np.r_[t, -t], 2 * self.nn)
        K = None
        if want_K:
            ka = k * np.minimum(pp / s, 1.0)
            K = sp.coo_matrix((np.r_[ka, ka, -ka, -ka], (np.r_[iu, il, iu, il], np.r_[iu, il, il, iu])),
                              shape=(2 * self.nn,) * 2).tocsr()
        return E, f, K

    def assemble_u(self, U, d, want_K=True):
        eps = self._eps(U)
        psip, psim, sigp, sigm, Cp, Cm = self.split_state(eps)
        dg = self._dgp(d).reshape(-1)
        g = self._g(dg)
        sig = g[:, None] * sigp + sigm
        f = self._opBT @ (sig.ravel() * self._w3)
        if self._contact is not None:
            _, fc, Kc = self._contact_terms(U, want_K)
            f = f + fc
        if not want_K:
            return f
        C = (g[:, None, None] * Cp + Cm).reshape(self.ne, self.ng, 3, 3)
        Ke = self._Ke_u(C)
        K = sp.coo_matrix((Ke.ravel(), (self._Iu, self._Ju)),
                          shape=(2 * self.nn, 2 * self.nn)).tocsr()
        if self._contact is not None:
            K = K + Kc
        return f, K

    # ------------------------------------------------------------------
    # energies
    # ------------------------------------------------------------------
    def elastic_energy(self, U, d):
        psip, psim = self.split_state(self._eps(U))[:2]
        g = self._g(self._dgp(d).reshape(-1))
        E = float(np.dot(g * psip + psim, self.detw.ravel()))
        return E if self._contact is None else E + self._contact_terms(U, False)[0]

    def fracture_energy(self, d):
        dg = self._dgp(d)
        gd = self._gradd(d)
        dens = self._w(dg) / self.ell + self.ell * np.sum(gd * self._flux(gd), axis=2)
        return float(np.sum(self.Gq / self.cw * dens * self.detw))

    def crack_surface(self, d=None):
        """Crack length (2-D) from the crack density function,
        ``int (w(d)/ell + ell |grad d|^2) / c_w dA`` (Kristensen et al. 2021, eq. 2.12).
        With a structural tensor ``A`` each part counts ``sqrt(n.A.n)`` times its length."""
        d = self.d if d is None else d
        dg = self._dgp(d)
        gd = self._gradd(d)
        dens = self._w(dg) / self.ell + self.ell * np.sum(gd * self._flux(gd), axis=2)
        return float(np.sum(dens / self.cw * self.detw))

    def initialize_crack(self, p0, p1, tol=1e-9):
        """Phase-field pre-crack along the segment ``p0 -> p1`` (no geometric slit).

        d = 1 is prescribed on the nodes within ``tol`` of the segment and the
        damage problem is solved once with zero driving force, giving the
        exponential profile away from the line; d is committed, so the lower
        bound (irreversibility) keeps it.  A prescribed-nodes crack adds no
        plateau, so the crack-density length of the line is close to its length.
        """
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        v = p1 - p0
        t = np.clip(((self.nodes - p0) @ v) / (v @ v), 0.0, 1.0)
        dist = np.linalg.norm(self.nodes - (p0 + t[:, None] * v), axis=1)
        line = np.flatnonzero(dist <= tol)
        dn, _ = self.solve_damage(np.zeros_like(self.H), lb=np.zeros(self.nn), fixed=line,
                                  fixed_vals=np.ones(len(line)), d0=np.zeros(self.nn))
        self.d = np.clip(dn, 0.0, 1.0)
        self.d_prev = self.d.copy()
        self.d_pre = self.d.copy()          # the pre-crack can never heal (lower bound)
        return self.crack_surface()

    def total_energy(self, U, d):
        return self.elastic_energy(U, d) + self.fracture_energy(d)

    # ------------------------------------------------------------------
    # damage subproblem (staggered): H given at Gauss points
    # ------------------------------------------------------------------
    def damage_system(self, Hgp):
        Gc, l = self.Gq, self.ell
        if self.model == "PFCZM":
            raise NotImplementedError(
                "PF-CZM damage equation is nonlinear in d; use solver='monolithic' "
                "or the staggered Newton path (step handles it)")
        N = self.Nq
        if self.model == "AT2":
            react = 2 * Hgp + Gc / l
            lap = Gc * l
            src = 2 * Hgp
        else:
            react = 2 * Hgp
            lap = 0.75 * Gc * l
            src = 2 * Hgp - 3 * Gc / (8 * l)
        A = sp.coo_matrix((self._Ke_d(react, lap).ravel(), (self._Id, self._Jd)),
                          shape=(self.nn, self.nn)).tocsr()
        b = self._opNT @ (src * self.detw).ravel()
        return A, b

    def solve_damage(self, Hgp, lb=None, fixed=None, fixed_vals=None, d0=None):
        """Solve the (bound-constrained) damage equation for a given history
        field.  Returns ``(d, n_active_set_iterations)``."""
        if lb is None:
            lb = np.zeros(self.nn)
        x0 = self.d if d0 is None else d0
        if self.model == "PFCZM":
            return self._solve_damage_newton(Hgp, lb, x0, fixed, fixed_vals)
        A, b = self.damage_system(Hgp)
        d, it = solve_bounded_spd(A, b, lb, x0=x0, fixed=fixed,
                                  fixed_vals=fixed_vals)
        return np.minimum(d, 1.0), it

    def _solve_damage_newton(self, Hgp, lb, d0, fixed=None, fixed_vals=None, tol=1e-9, maxit=40):
        """Damage solve for models whose damage equation is nonlinear in d (PF-CZM): for the frozen driving
        field ``Hgp`` minimise  int g(d) H + Gc/c_w (w(d)/l + l |grad d|^2)  subject to d >= lb by Newton steps,
        each a bound-constrained SPD solve (a diagonal shift is added if the Hessian is not positive definite)
        with a backtracking line search on the energy."""
        N, G, w = self.Nq, self.G, self.detw
        Gc, l, cw = self.Gq, self.ell, self.cw
        lapl = np.einsum("eqij,eq->eij", self._GG, 2 * Gc * l / cw * w)
        d = np.clip(np.asarray(d0, float), lb, 1.0).copy()
        if fixed is not None and len(fixed):
            d[np.asarray(fixed)] = np.asarray(fixed_vals, float)

        def energy(dv):
            dg = self._dgp(dv)
            gd = self._gradd(dv)
            e = self._g(dg) * Hgp + Gc / cw * (self._w(dg) / l + l * np.sum(gd * self._flux(gd), axis=2))
            return float(np.sum(e * w))

        for it in range(maxit):
            dg = self._dgp(d)
            gd = self._flux(self._gradd(d))
            coef = self._dg(dg) * Hgp + Gc / cw * self._dw(dg) / l
            Re = np.einsum("eq,qi,eq->ei", coef, N, w) + np.einsum("eqkn,eqk,eq->en", G, gd, 2 * Gc * l / cw * w)
            R = np.bincount(self.elems.ravel(), Re.ravel(), self.nn)
            cdd = self._ddg(dg) * Hgp + Gc / cw * self._ddw(dg) / l
            Ke = np.einsum("eq,qi,qj,eq->eij", cdd, N, N, w) + lapl
            K = sp.coo_matrix((Ke.ravel(), (self._Id, self._Jd)), shape=(self.nn,) * 2).tocsr()
            dd, _ = solve_bounded_spd(K + 1e-12 * sp.identity(self.nn) * abs(K.diagonal()).max(), -R, lb - d,
                                      x0=np.zeros(self.nn), fixed=fixed,
                                      fixed_vals=None if fixed is None else np.zeros(len(fixed)))
            E0, alpha = energy(d), 1.0
            for _ in range(12):
                dn = np.clip(d + alpha * dd, lb, 1.0)
                if energy(dn) <= E0 + 1e-14 * abs(E0):
                    break
                alpha *= 0.5
            step = np.max(np.abs(dn - d))
            d = dn
            if step < tol:
                break
        return d, it + 1

    # ------------------------------------------------------------------
    # monolithic residual / Hessian blocks
    # ------------------------------------------------------------------
    def _assemble_full(self, U, d, want_K=True, clip_dd=False):
        if self.split == "stress":
            raise NotImplementedError("split='stress' is not variational: no monolithic Hessian")
        eps = self._eps(U)
        psip, psim, sigp, sigm, Cp, Cm = self.split_state(eps)
        dg = self._dgp(d).reshape(-1)
        g, dgp_, ddg_ = self._g(dg), self._dg(dg), self._ddg(dg)
        sig = g[:, None] * sigp + sigm
        Ru = self._opBT @ (sig.ravel() * self._w3)
        Kuu = None
        if want_K:
            C = (g[:, None, None] * Cp + Cm).reshape(self.ne, self.ng, 3, 3)
            Kuu_e = self._Ke_u(C)
            Kuu = sp.coo_matrix((Kuu_e.ravel(), (self._Iu, self._Ju)),
                                shape=(2 * self.nn,) * 2).tocsr()
        if self._contact is not None:
            _, fc, Kc = self._contact_terms(U, want_K)
            Ru = Ru + fc
            if want_K:
                Kuu = Kuu + Kc
        # damage residual
        N = self.Nq
        Gc, l, cw = self.Gq, self.ell, self.cw
        gd = self._gradd(d)
        dg2 = dg.reshape(self.ne, self.ng)
        psip2 = psip.reshape(self.ne, self.ng)
        coef = (dgp_.reshape(self.ne, self.ng) * psip2
                + Gc / cw * self._dw(dg2) / l)
        Rd = self._opNT @ (coef * self.detw).ravel() \
            + self._opGT @ ((self._flux(gd) * np.broadcast_to(2 * Gc * l / cw, self.detw.shape)[:, :, None]).ravel() * self._w2)
        if not want_K:
            return Ru, Rd, None, None, None
        # K_dd
        cdd = (ddg_.reshape(self.ne, self.ng) * psip2
               + Gc / cw * self._ddw(dg2) / l)
        if clip_dd:                       # positive-definite preconditioner (PF-CZM: alpha'' < 0)
            cdd = np.maximum(cdd, 0.0)
        Kdd_e = self._Ke_d(cdd, 2 * Gc * l / cw)
        Kdd = sp.coo_matrix((Kdd_e.ravel(), (self._Id, self._Jd)),
                            shape=(self.nn,) * 2).tocsr()
        # K_ud  (ndof_u x nn)
        dsig = (dgp_[:, None] * sigp).reshape(self.ne, self.ng, 3)
        Kud_e = np.einsum("eqki,eqk,qj,eq->eij", self.B, dsig, N, self.detw)
        rows = (self.edofs_u[:, :, None] * np.ones((1, 1, self.npe), int)).ravel()
        cols = (self.elems[:, None, :] * np.ones((1, 2 * self.npe, 1), int)).ravel()
        Kud = sp.coo_matrix((Kud_e.ravel(), (rows, cols)),
                            shape=(2 * self.nn, self.nn)).tocsr()
        return Ru, Rd, Kuu, Kud, Kdd

    # ------------------------------------------------------------------
    # load step
    # ------------------------------------------------------------------
    def _free(self, pdofs):
        m = np.ones(2 * self.nn, bool)
        m[pdofs] = False
        return np.flatnonzero(m)

    def _newton_u(self, U, d, pdofs, free, rtol, maxit):
        for it in range(maxit):
            f, K = self.assemble_u(U, d)
            r = f[free]
            if np.linalg.norm(r) <= rtol * max(np.linalg.norm(f), 1e-300) + 1e-14:
                return U, it, True
            K_ff = K[free][:, free].tocsc()
            dU = _sparse_direct.solve(K_ff, -r)
            alpha = 1.0
            if it >= 6 or (self._contact is not None and it >= 1):
                # cycling (energy split / contact switching): the energy is convex in u, so a
                # line search on the directional derivative makes the Newton iteration converge
                def slope(al):
                    Un = U.copy(); Un[free] += al * dU
                    return float(self.assemble_u(Un, d, want_K=False)[free] @ dU)
                s0 = abs(float(r @ dU))
                if slope(1.0) > 0.1 * s0:
                    lo, hi = 0.0, 1.0
                    for _ in range(25):
                        alpha = 0.5 * (lo + hi)
                        sl = slope(alpha)
                        if abs(sl) <= 0.1 * s0:
                            break
                        lo, hi = (lo, alpha) if sl > 0 else (alpha, hi)
            U[free] += alpha * dU
        return U, maxit, False

    def step(self, pdofs, pvals, solver="staggered", tol_energy=1e-6,
             tol_d=1e-4, tol_res=1e-8, max_iter=None, commit=True):
        """Advance one load step with prescribed displacements ``pvals`` on
        ``pdofs``.  Returns an info dict ``{converged, iterations, energy,
        reaction (f_int), newton_u, ...}``; the model state is committed on
        convergence (``commit=True``)."""
        pdofs = np.asarray(pdofs, int)
        pvals = np.asarray(pvals, float)
        if solver == "staggered":
            info = self._step_staggered(pdofs, pvals, tol_energy, tol_d, tol_res,
                                        max_iter or 500)
        elif solver in ("bfgs", "monolithic") and self.GIIc_ratio is not None:
            raise NotImplementedError("GIIc_ratio changes the driving force and is not variational: use solver='staggered'")
        elif solver == "bfgs":
            if self.split == "stress":
                raise NotImplementedError("split='stress' is not variational: use solver='staggered'")
            info = self._step_bfgs(pdofs, pvals, tol_res, max_iter or 400)
            if not info["converged"] and self.irrev == "bound":
                # damage localisation: quasi-Newton can stall (hundreds of iterations);
                # retry the increment with the damped Newton + safeguard step
                info2 = self._step_monolithic(pdofs, pvals, tol_res, 100)
                if info2["converged"]:
                    info = info2 | {"fallback": "newton", "bfgs_reason": info.get("reason")}
        elif solver == "monolithic":
            if self.split == "stress":
                raise NotImplementedError("split='stress' is not variational: use solver='staggered'")
            info = self._step_monolithic(pdofs, pvals, tol_res, max_iter or 100)
        else:
            raise ValueError("solver must be 'staggered', 'monolithic' or 'bfgs'")
        if info["converged"] and commit:
            self.U, self.d = info.pop("_U"), info.pop("_d")
            self.H = np.maximum(self.H, self.psi_plus(self.U))
            self.d_prev = self.d.copy()
        elif "_U" in info:
            info["U"], info["d"] = info.pop("_U"), info.pop("_d")   # trial state (not committed)
        return info

    def rebuilt(self, nodes, elements):
        """New model with the same material / regularisation parameters on another mesh."""
        c = dict(self._ctor)
        if np.ndim(c["Gc"]):
            raise NotImplementedError("rebuilt() with an element-wise Gc is not supported")
        return PhaseFieldFE(nodes, elements, c.pop("E"), c.pop("nu"), c.pop("Gc"),
                            c.pop("ell"), **c)

    def _lower_bound(self):
        pre = getattr(self, "d_pre", None)
        base = np.maximum(self.d_prev, 0.0) if self.irrev == "bound" else np.zeros(self.nn)
        return base if pre is None else np.maximum(base, pre)

    def _step_staggered(self, pdofs, pvals, tol_E, tol_d, tol_res, maxit):
        U = self.U.copy(); d = self.d.copy()
        U[pdofs] = pvals
        free = self._free(pdofs)
        lb = self._lower_bound()
        Eprev = None
        n_newton = 0
        n_as = 0
        for k in range(maxit):
            U, nn_, ok = self._newton_u(U, d, pdofs, free, tol_res, 30 if self._contact is None else 100)
            n_newton += nn_
            if not ok:
                return {"converged": False, "iterations": k + 1, "newton_u": n_newton}
            psi_p = self.psi_plus(U)
            Hgp = np.maximum(self.H, psi_p) if self.irrev == "history" else psi_p
            dn, nas = self.solve_damage(Hgp, lb=lb, d0=d)
            n_as += nas
            ddmax = float(np.max(np.abs(dn - d)))
            d = dn
            if k == 0 and ddmax < 1e-13:
                Etot = self.total_energy(U, d)
                return self._finish(U, d, k + 1, n_newton, n_as, Etot)
            Etot = self.total_energy(U, d)
            if Eprev is not None and abs(Etot - Eprev) <= tol_E * max(abs(Etot), 1e-300) \
                    and ddmax <= tol_d:
                return self._finish(U, d, k + 1, n_newton, n_as, Etot)
            Eprev = Etot
        return {"converged": False, "iterations": maxit, "newton_u": n_newton}

    def _finish(self, U, d, it, nn_, nas, Etot):
        f = self.assemble_u(U, d, want_K=False)
        return {"converged": True, "iterations": it, "newton_u": nn_,
                "active_set_iterations": nas, "energy": Etot,
                "elastic": self.elastic_energy(U, d),
                "fracture": self.fracture_energy(d), "reaction": f,
                "_U": U, "_d": d}

    def commit_step(self, info):
        """Commit a converged trial state returned by ``step(..., commit=False)``."""
        self.U, self.d = info["U"], info["d"]
        self.H = np.maximum(self.H, self.psi_plus(self.U))
        self.d_prev = self.d.copy()

    def _step_bfgs(self, pdofs, pvals, rtol, maxit, memory=30, refactor_every=8, keep_memory=False):
        """Quasi-Newton monolithic step (Kristensen & Martinez-Paneda 2020).

        L-BFGS on the energy gradient ``[R_u(free), R_d(free)]`` in the
        variables (u, d).  The initial inverse Hessian is the factorised
        block-diagonal ``diag(K_uu, K_dd)`` of the state at the start of the
        increment (coupling terms dropped, paper eq. 26); the factorisation is
        reused for every iteration, so no Hessian is assembled or factorised
        inside the loop.  Bounds ``lb <= d <= 1`` are handled by projection
        with the active set masked out of the gradient (memory reset when the
        active set changes); acceptance is an Armijo energy line search.
        Convergence: ``|r| <= rtol*|r_ref| + 1e-13`` as in the Newton step.
        """
        U = self.U.copy(); d = self.d.copy()
        U[pdofs] = pvals
        free_u = self._free(pdofs)
        nu_, nd = len(free_u), self.nn
        lb = self._lower_bound()
        d = np.minimum(np.maximum(d, lb), 1.0)
        facs = {}

        def refactor(U_, d_):
            """Block-diagonal initial matrix diag(K_uu, K_dd) at the current state
            (Wu, Huang & Nguyen 2020: re-formed after a fixed number of iterations)."""
            _, _, Kuu_, _, Kdd_ = self._assemble_full(U_, d_, clip_dd=True)
            facs["u"] = _sparse_direct.factor(Kuu_[free_u][:, free_u])
            sc = float(abs(Kdd_.diagonal()).mean())
            dg_ = Kdd_.diagonal()
            sh = 1e-10 * sc + max(0.0, -float(dg_.min()) + 1e-6 * sc)   # keep K_dd positive on its diagonal
            facs["d"] = _sparse_direct.factor(Kdd_ + sh * sp.identity(nd))

        refactor(U, d)

        def grad(U_, d_):
            Ru, Rd, *_ = self._assemble_full(U_, d_, want_K=False)
            act = ((d_ <= lb + 1e-12) & (Rd > 0)) | ((d_ >= 1 - 1e-12) & (Rd < 0))
            Rd = np.where(act, 0.0, Rd)
            return np.concatenate([Ru[free_u], Rd]), act

        def H0(v):
            return np.concatenate([facs["u"].solve(v[:nu_]), facs["d"].solve(v[nu_:])])

        r, act = grad(U, d)
        ref = max(np.linalg.norm(r), 1e-300)
        E0 = self.total_energy(U, d)
        S, Y = [], []
        n_resets = 0
        n_ls = 0
        n_refac = 0
        since = 0
        for it in range(maxit + 1):
            nr = np.linalg.norm(r)
            if refactor_every and since >= refactor_every:
                refactor(U, d); S, Y = (S, Y) if keep_memory else ([], []); since = 0; n_refac += 1
            since += 1
            if nr <= rtol * ref + 1e-13:
                return self._finish(U, d, it, 0, n_ls, E0) \
                    | {"newton_u": 0, "line_search_steps": n_ls, "memory_resets": n_resets,
                       "refactorisations": n_refac}
            if it == maxit:
                break
            q = r.copy(); al = []
            for s_, y_ in zip(reversed(S), reversed(Y)):
                a_ = (s_ @ q) / (y_ @ s_)
                al.append(a_); q -= a_ * y_
            z = H0(q)
            for (s_, y_), a_ in zip(zip(S, Y), reversed(al)):
                z += s_ * (a_ - (y_ @ z) / (y_ @ s_))
            p = -z
            p[nu_:][act] = 0.0
            slope = float(r @ p)
            if slope >= 0:
                S, Y = [], []; n_resets += 1
                p = -H0(r); p[nu_:][act] = 0.0
                slope = float(r @ p)
                if slope >= 0:
                    return {"converged": False, "iterations": it, "reason": "not a descent direction"}
            alpha = 1.0
            for ls in range(20):
                Un = U.copy(); Un[free_u] += alpha * p[:nu_]
                dn = np.minimum(np.maximum(d + alpha * p[nu_:], lb), 1.0)
                En = self.total_energy(Un, dn)
                if En <= E0 + 1e-4 * alpha * slope + 1e-14 * abs(E0):
                    break
                alpha *= 0.5
            else:
                if S:
                    S, Y = [], []; n_resets += 1
                    continue
                return {"converged": False, "iterations": it, "reason": "line search"}
            n_ls += ls
            rn, actn = grad(Un, dn)
            s_vec = np.concatenate([Un[free_u] - U[free_u], dn - d])
            y_vec = rn - r
            if not np.array_equal(act, actn):
                S, Y = [], []; n_resets += 1
            elif float(s_vec @ y_vec) > 1e-12 * np.linalg.norm(s_vec) * np.linalg.norm(y_vec):
                S.append(s_vec); Y.append(y_vec)
                if len(S) > memory:
                    S.pop(0); Y.pop(0)
            U, d, r, act, E0 = Un, dn, rn, actn, En
        return {"converged": False, "iterations": maxit, "reason": "max iterations"}

    def _step_monolithic(self, pdofs, pvals, rtol, maxit):
        U = self.U.copy(); d = self.d.copy()
        U[pdofs] = pvals
        free_u = self._free(pdofs)
        nu_, nd = len(free_u), self.nn
        lb = self._lower_bound()
        d = np.minimum(np.maximum(d, lb), 1.0)
        nls_total = 0
        n_sweeps = 0
        ref = None
        for it in range(maxit + 1):
            Ru, Rd, Kuu, Kud, Kdd = self._assemble_full(U, d)
            act = ((d <= lb + 1e-12) & (Rd > 0)) | ((d >= 1 - 1e-12) & (Rd < 0))
            fd = np.flatnonzero(~act)
            r = np.concatenate([Ru[free_u], Rd[fd]])
            nr = np.linalg.norm(r)
            if ref is None:
                ref = max(np.linalg.norm(Ru), np.linalg.norm(Rd), 1e-300)
            if nr <= rtol * ref + 1e-13:
                return self._finish(U, d, it, 0, nls_total, self.total_energy(U, d)) \
                    | {"newton_u": 0, "line_search_steps": nls_total, "safeguard_sweeps": n_sweeps}
            if it == maxit:
                break
            # (a Newton-decrement test below also accepts the state: once the
            # specimen has separated, force residuals fall below any scale
            # fixed by the first iterate)
            Kff = Kuu[free_u][:, free_u]
            Kfd = Kud[free_u][:, fd]
            Kdf = Kfd.T
            Kdd_ = Kdd[fd][:, fd]
            Kmat = sp.bmat([[Kff, Kfd], [Kdf, Kdd_]], format="csc")
            scale = float(abs(Kmat.diagonal()).mean())
            shift = 0.0
            for _ in range(12):
                try:
                    dx = _sparse_direct.solve(Kmat + shift * sp.identity(Kmat.shape[0], format="csc"), -r)
                except Exception:
                    dx = None
                if dx is not None and np.all(np.isfinite(dx)) and float(r @ dx) < 0:
                    break
                shift = scale * 1e-4 if shift == 0 else shift * 4
            else:
                dx = -r / scale
            dU, dD = dx[:nu_], dx[nu_:]
            E0 = self.total_energy(U, d)
            slope = float(r @ dx)
            if shift == 0.0 and abs(slope) <= 1e-13 * max(abs(E0), 1e-300):
                return self._finish(U, d, it, 0, nls_total, E0) \
                    | {"newton_u": 0, "line_search_steps": nls_total, "safeguard_sweeps": n_sweeps}
            alpha = 1.0
            for ls in range(14):
                Un = U.copy(); Un[free_u] += alpha * dU
                dn = d.copy(); dn[fd] = np.minimum(np.maximum(d[fd] + alpha * dD, lb[fd]), 1.0)
                if self.total_energy(Un, dn) <= E0 + 1e-4 * alpha * slope + 1e-14 * abs(E0):
                    break
                alpha *= 0.5
            else:
                return {"converged": False, "iterations": it, "reason": "line search"}
            nls_total += ls
            U, d = Un, dn
            # safeguard (indefinite Hessian / tiny accepted step): one
            # alternate-minimisation sweep, which is energy-decreasing by
            # construction (each half-step is an exact minimisation).
            if (alpha < 0.1 or shift > 0.0) and self.model != "PFCZM":
                U, _, okU = self._newton_u(U, d, pdofs, free_u, rtol, 30)
                if okU:
                    dn2, _ = self.solve_damage(self.psi_plus(U), lb=lb, d0=d)
                    d = dn2
                    n_sweeps += 1
        return {"converged": False, "iterations": maxit, "reason": "max iterations"}


# --------------------------------------------------------------------------
def run_displacement_control(model, fixed_dofs, load_dofs, load_pattern, amplitudes,
                             solver="staggered", fixed_vals=None, callback=None,
                             max_cutbacks=6, adaptive=False, jump=0.5, d_low=0.7,
                             restart_factor=0.1, **step_kw):
    """Drive ``model`` through prescribed amplitudes of a displacement pattern.

    ``load_dofs``/``load_pattern`` define the loaded dofs and their unit
    displacement pattern; each step prescribes ``amp * load_pattern`` there and
    ``fixed_vals`` (default 0) on ``fixed_dofs``.  A failed step is retried
    with the increment halved (up to ``max_cutbacks``).  ``adaptive=True``
    adds the restart rule of Kristensen & Martinez-Paneda (2020): once per run,
    if any node's damage rises by more than ``jump`` while it was below
    ``d_low``, the increment is discarded and redone in ``1/restart_factor``
    pieces of ``restart_factor`` times its size.  Returns dict of arrays
    ``amp, force (sum of reactions on load_dofs along the pattern), elastic,
    fracture, iters`` plus ``failed`` flag.
    """
    fixed_dofs = np.asarray(fixed_dofs, int)
    load_dofs = np.asarray(load_dofs, int)
    pat = np.asarray(load_pattern, float)
    fv = np.zeros(len(fixed_dofs)) if fixed_vals is None else np.asarray(fixed_vals, float)
    pdofs = np.concatenate([fixed_dofs, load_dofs])
    out = {k: [] for k in ("amp", "force", "elastic", "fracture", "iters", "newton_u")}
    out["failed"] = False
    out["restarts"] = 0
    used = False
    a_cur = 0.0
    for a_t in amplitudes:
        todo = [(a_t - a_cur, 0)]
        while todo:
            inc, depth = todo.pop()
            a_try = a_cur + inc
            trial = adaptive and not used
            info = model.step(pdofs, np.concatenate([fv, a_try * pat]),
                              solver=solver, commit=not trial, **step_kw)
            if info["converged"] and trial:
                dold = model.d
                if np.any((info["d"] - dold > jump) & (dold < d_low)):
                    used = True
                    out["restarts"] += 1
                    n = int(round(1.0 / restart_factor))
                    todo.extend([(inc * restart_factor, depth)] * n)
                    continue
                model.commit_step(info)
            if info["converged"]:
                a_cur = a_try
                out["amp"].append(a_cur)
                out["force"].append(float(info["reaction"][load_dofs] @ pat))
                out["elastic"].append(info["elastic"])
                out["fracture"].append(info["fracture"])
                out["iters"].append(info["iterations"])
                out["newton_u"].append(info.get("newton_u", 0))
                if callback:
                    callback(model, a_cur, info)
            else:
                if depth >= max_cutbacks:
                    out["failed"] = True
                    out["fail_reason"] = info.get("reason", "no convergence")
                    out["fail_amp"] = a_try
                    return {k: (np.array(v) if isinstance(v, list) else v)
                            for k, v in out.items()}
                todo.append((inc / 2, depth + 1)); todo.append((inc / 2, depth + 1))
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in out.items()}


def analytic_homogeneous_response(eps, Ep, Gc, ell, model="AT2"):
    """Closed-form 1-D homogeneous response (stress, damage) for a bar with
    unsplit energy and effective modulus ``Ep`` (monotonic loading).

    AT2: d = Ep e^2 / (Ep e^2 + Gc/l).   AT1: d = 0 below
    e_c = sqrt(3 Gc / (8 l Ep)), then d = 1 - 3 Gc / (8 l Ep e^2).
    Returns ``(sigma, d)`` with sigma = (1-d)^2 Ep e.
    """
    e = np.asarray(eps, float)
    if model.upper() == "AT2":
        d = Ep * e ** 2 / (Ep * e ** 2 + Gc / ell)
    elif model.upper() == "AT1":
        ec2 = 3 * Gc / (8 * ell * Ep)
        d = np.where(e ** 2 > ec2, 1 - ec2 / np.maximum(e ** 2, 1e-300), 0.0)
    else:
        raise ValueError("model must be AT1 or AT2")
    return (1 - d) ** 2 * Ep * e, d
