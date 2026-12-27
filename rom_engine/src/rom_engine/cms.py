# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
cms.py -- component mode synthesis: Guyan (static) condensation and Craig-Bampton substructure
reduction, plus coupling of reduced substructures into one reduced model.

WHY. Classic structural-dynamics reduction for assemblies. Each substructure is reduced on its own
(offline, possibly by different teams or from different FE models) while its INTERFACE degrees of
freedom stay physical, so substructures can be joined, replaced or modified without re-reducing the
rest. The package's other methods reduce a whole model at once; this one is about reducing parts.

METHODS.
  * `guyan(K, M, master)`           static condensation: keep `master` DOFs, slave DOFs follow
                                     statically. Exact for static loads on the master DOFs; the mass
                                     is approximate, so frequencies are accurate only for modes much
                                     lower than the first slave-DOF mode.
  * `craig_bampton(K, M, interface, n_modes)`
                                     Craig-Bampton (Hurty/Craig-Bampton fixed-interface method): the
                                     basis is  [ constraint modes | fixed-interface normal modes ].
                                     Reduced coordinates are [interface displacements; modal
                                     amplitudes]. K_r is block-diagonal in the modal part (the
                                     eigenvalues) and M_r has identity there (mass-normalised modes).
  * `couple(subs, interface_maps)`  joins several Craig-Bampton substructures by identifying their
                                     interface DOFs (displacement compatibility), giving one reduced
                                     model with `solve_modal()`; its interface can be reduced afterwards.
  * `free_interface_cms(...)`       Rubin and MacNeal: modes of the part with the interface free, plus the flexibility of
                                     the modes left out; with interface coordinates they can be joined by `couple`.

Everything works on plain arrays; the package's usual rule (never imports fea_engine). Interface DOFs
must be listed in the same physical order in every substructure that shares them (the
`interface_maps` give each substructure's interface DOF a global interface index).

CHECKED IN THE TESTS against full-order eigenfrequencies of a beam split into two substructures,
including the exactness limit (keeping all fixed-interface modes reproduces the full model) and the
expected monotone improvement with the number of retained modes.

References (methods in this module are adopted from):
  - W. C. Hurty (1965), "Dynamic analysis of structural systems using component modes", AIAA J. 3(4)
  - R. R. Craig Jr., M. C. C. Bampton (1968), "Coupling of substructures for dynamic analyses", AIAA J. 6(7)
  - R. H. MacNeal (1971), "A hybrid method of component mode synthesis", Comput. Struct. 1(4)
  - S. Rubin (1975), "Improved component-mode representation for structural dynamic analysis", AIAA J. 13(8)
  - M. P. Castanier, Y.-C. Tan, C. Pierre (2001), "Characteristic constraint modes for component mode synthesis", AIAA J. 39(6)
  - P. Tiso, M. Karamooz Mahdiabadi, J. Marconi (2021), "Modal methods for reduced order modeling", Chapter 4, ETH Research Collection, doi:10.3929/ethz-b-000526692
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh


def _arr(x):
    return np.asarray(x, dtype=float)


def _mat(A):
    """Dense float array, or CSR if the matrix is scipy sparse."""
    return A.tocsr().astype(float) if sp.issparse(A) else _arr(A)


def _factor(A):
    return spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def _dense(A):
    return A.toarray() if sp.issparse(A) else A


def reduced_frequencies(K, M, n=None):
    """Lowest n angular frequencies and shapes of K x = w^2 M x for dense reduced matrices.  M may be singular (coordinates without mass, as
    in MacNeal's method); their infinite frequencies are left out.  K may have rigid-body motions."""
    K, M = _arr(K), _arr(M)
    try:
        w2, X = eigh(K, M)
    except np.linalg.LinAlgError:
        s = 1e-9 * np.trace(K) / max(np.trace(M), 1e-300)
        mu, X = eigh(M, K + s * M)
        keep = np.flatnonzero(mu > 1e-13 * mu[-1])[::-1]
        w2, X = 1.0 / mu[keep] - s, X[:, keep] / np.sqrt(mu[keep])
    return np.sqrt(np.clip(w2[:n], 0.0, None)), X[:, :n]


def _split(n, keep):
    keep = np.asarray(keep, dtype=int)
    if len(set(keep.tolist())) != len(keep) or keep.min(initial=0) < 0 or keep.max(initial=-1) >= n:
        raise ValueError("DOF list must contain distinct indices inside 0..n-1")
    rest = np.setdiff1d(np.arange(n), keep)
    return keep, rest


# ----------------------------------------------------------------------------- Guyan
@dataclass
class GuyanModel:
    T: np.ndarray            # (n, n_master) static transformation  u = T u_master
    K: np.ndarray
    M: np.ndarray
    master: np.ndarray
    slave: np.ndarray

    def expand(self, u_master):
        return self.T @ _arr(u_master)


def guyan(K, M, master):
    """Static (Guyan-Irons) condensation onto the `master` DOFs.

    u = T u_m with T = [I; -K_ss^-1 K_sm] (rows ordered like the original DOFs).  Dense or scipy sparse matrices."""
    K, M = _mat(K), _mat(M)
    n = K.shape[0]
    master, slave = _split(n, master)
    Ksm = K[np.ix_(slave, master)]
    Kss = K[np.ix_(slave, slave)]
    Psi = -(_factor(Kss).solve(_dense(Ksm)) if sp.issparse(K) else np.linalg.solve(Kss, Ksm))
    T = np.zeros((n, len(master)))
    T[master, :] = np.eye(len(master))
    T[slave, :] = Psi
    return GuyanModel(T, T.T @ (K @ T), T.T @ (M @ T), master, slave)


# ----------------------------------------------------------------------------- Craig-Bampton
@dataclass
class CraigBamptonModel:
    """Reduced substructure. Coordinates: [u_interface (n_b); modal amplitudes eta (n_m)]."""
    T: np.ndarray                 # (n, n_b + n_m) basis: constraint modes then fixed-interface modes
    K: np.ndarray                 # (n_b+n_m)^2
    M: np.ndarray
    interface: np.ndarray         # original DOF indices of the interface (n_b)
    internal: np.ndarray          # original DOF indices of the internal DOFs
    omega_fixed: np.ndarray       # fixed-interface natural frequencies [rad/s] kept
    n_interface: int
    n_modes: int

    def expand(self, coords):
        """Full-order displacement from reduced coordinates."""
        return self.T @ _arr(coords)

    @property
    def freq_fixed_hz(self):
        return self.omega_fixed / (2 * np.pi)


def craig_bampton(K, M, interface, n_modes=None):
    """Craig-Bampton reduction of one substructure.

    Parameters
    ----------
    K, M : (n, n) full-order stiffness and mass (symmetric; K may be singular only through the
        interface, i.e. K_ii must be positive definite).
    interface : indices of boundary (interface) DOFs kept physical.
    n_modes : number of fixed-interface normal modes to keep (default: all; needed for scipy sparse matrices, which are
        factorised once and never made dense).
    """
    K, M = _mat(K), _mat(M)
    n = K.shape[0]
    b, i = _split(n, interface)
    Kii, Kib = K[np.ix_(i, i)], K[np.ix_(i, b)]
    Mii = M[np.ix_(i, i)]
    nm = len(i) if n_modes is None else int(min(n_modes, len(i)))
    if sp.issparse(K):
        if n_modes is None or nm > len(i) - 2:
            raise ValueError("give n_modes, smaller than the number of internal DOFs, for sparse matrices")
        lu = _factor(Kii)
        w2, Phi = (np.zeros(0), np.zeros((len(i), 0))) if nm == 0 else spla.eigsh(
            Kii, nm, Mii, sigma=0, OPinv=spla.LinearOperator(Kii.shape, lu.solve))
        o = np.argsort(w2)
        w2, Phi = w2[o], Phi[:, o]
    else:
        w2, Phi = eigh(Kii, Mii)
    if len(w2) and w2[0] <= 0:
        raise ValueError("K_ii is not positive definite: the internal DOFs are not constrained by the "
                         "interface (rigid-body motion left over)")
    Phi = Phi[:, :nm]                         # mass-normalised: Phi^T M_ii Phi = I
    Psi = -(lu.solve(_dense(Kib)) if sp.issparse(K) else np.linalg.solve(Kii, Kib))          # constraint modes
    T = np.zeros((n, len(b) + nm))
    T[b, :len(b)] = np.eye(len(b))
    T[i, :len(b)] = Psi
    T[i, len(b):] = Phi
    Kr = T.T @ (K @ T)
    Mr = T.T @ (M @ T)
    # these blocks are known analytically; set them exactly instead of keeping round-off noise
    nb = len(b)
    Kr[:nb, nb:] = 0.0
    Kr[nb:, :nb] = 0.0
    Kr[nb:, nb:] = np.diag(w2[:nm])
    Mr[nb:, nb:] = np.eye(nm)
    return CraigBamptonModel(T, Kr, Mr, b, i, np.sqrt(w2[:nm]), len(b), nm)


# ----------------------------------------------------------------------------- coupling
class CoupledModel:
    """Several substructures joined at shared interface DOFs: Craig-Bampton models, or free-interface models with
    coordinates "interface", in any combination.

    Global coordinates: [global interface DOFs (n_g); modes of substructure 0; modes of 1; ...].
    """

    def __init__(self, subs, interface_maps):
        if len(subs) != len(interface_maps):
            raise ValueError("one interface map per substructure")
        maps = [np.asarray(m, dtype=int) for m in interface_maps]
        for s, m in zip(subs, maps):
            if len(m) != s.n_interface:
                raise ValueError("interface map length must equal the substructure's n_interface")
        self.subs, self.maps = list(subs), maps
        self.n_g = int(max(m.max() for m in maps)) + 1
        self.offsets = np.cumsum([0] + [s.n_modes for s in subs]) + self.n_g
        n_tot = self.n_g + sum(s.n_modes for s in subs)
        K = np.zeros((n_tot, n_tot))
        M = np.zeros((n_tot, n_tot))
        for k, (s, m) in enumerate(zip(subs, maps)):
            # local -> global coordinate index of each reduced coordinate of this substructure
            gidx = np.concatenate([m, self.offsets[k] + np.arange(s.n_modes)])
            K[np.ix_(gidx, gidx)] += s.K
            M[np.ix_(gidx, gidx)] += s.M
        self.K, self.M = K, M

    @property
    def n(self):
        return self.K.shape[0]

    def solve_modal(self, n_modes=6):
        """Lowest natural frequencies [Hz] and shapes in reduced coordinates."""
        w, X = reduced_frequencies(self.K, self.M, n_modes)
        return w / (2 * np.pi), X

    def reduce_interface(self, n_keep=None, shapes=None):
        """Replace the interface DOFs of the whole assembly by a few shapes; returns a `ReducedCoupledModel`.

        n_keep : keep the lowest modes of the interface block of the assembled matrices (characteristic constraint modes,
            Castanier et al. 2001; Guyan condensation of the assembly onto its interfaces).
        shapes : or give the shapes, (n_g, k), for example the rigid motions of each interface."""
        if (n_keep is None) == (shapes is None):
            raise ValueError("give either n_keep or shapes")
        g = self.n_g
        S = reduced_frequencies(self.K[:g, :g], self.M[:g, :g], n_keep)[1] if shapes is None else _arr(shapes)
        return ReducedCoupledModel(self, S)

    def local_coords(self, k, x):
        """Reduced coordinates of substructure k extracted from a global reduced vector x."""
        s = self.subs[k]
        gidx = np.concatenate([self.maps[k], self.offsets[k] + np.arange(s.n_modes)])
        return x[gidx]

    def expand(self, k, x):
        """Full-order displacement of substructure k for a global reduced vector x."""
        return self.subs[k].expand(self.local_coords(k, x))


class ReducedCoupledModel:
    """`CoupledModel` with interface shapes.  Coordinates: [amplitudes of the shapes; modes of the parts]."""

    def __init__(self, parent, S):
        self.parent, self.S = parent, S
        g, k = parent.n_g, S.shape[1]
        self.K, self.M = (np.block([[S.T @ A[:g, :g] @ S, S.T @ A[:g, g:]], [A[g:, :g] @ S, A[g:, g:]]])
                          for A in (parent.K, parent.M))
        self.n_shapes = k

    @property
    def n(self):
        return self.K.shape[0]

    def solve_modal(self, n_modes=6):
        """Lowest natural frequencies [Hz] and shapes in reduced coordinates."""
        w, X = reduced_frequencies(self.K, self.M, n_modes)
        return w / (2 * np.pi), X

    def expand(self, k, x):
        """Full-order displacement of substructure k."""
        return self.parent.expand(k, np.concatenate([self.S @ x[:self.n_shapes], x[self.n_shapes:]]))


def couple(subs, interface_maps):
    """Join reduced substructures (Craig-Bampton, or free-interface with interface coordinates); see `CoupledModel`."""
    return CoupledModel(subs, interface_maps)


# ----------------------------------------------------------------------------- 
# Free-interface methods and interface reduction (Tiso, Karamooz Mahdiabadi and Marconi 2021, Section 4.4;
# Rubin 1975; MacNeal 1971; Castanier, Tan and Pierre 2001 for characteristic constraint modes).
@dataclass
class FreeInterfaceModel:
    """Free-interface reduction of one substructure.

    coordinates "interface": [u_interface (n_b); modal amplitudes (n_modes)], ready for `couple`, like a Craig-Bampton
    model.  coordinates "residual" (method 'rubin' only): [modal amplitudes; residual-flexibility amplitudes]."""
    T: np.ndarray
    K: np.ndarray
    M: np.ndarray
    method: str
    omega_free: np.ndarray       # free-interface frequencies [rad/s] kept (zero for rigid motions)
    interface: np.ndarray
    n_modes: int
    coordinates: str = "residual"

    @property
    def n_interface(self):
        if self.coordinates != "interface":
            raise ValueError("this model has no physical interface coordinates; build it with coordinates='interface'")
        return len(self.interface)

    def expand(self, coords):
        return self.T @ _arr(coords)


def _free_modes_and_flexibility(K, M, b, nm):
    """The `nm` lowest free-interface modes (rigid motions first), their eigenvalues, and the flexibility that the other
    modes give the interface: columns b of the sum of phi phi^T / lambda over the modes that were left out."""
    n = K.shape[0]
    if sp.issparse(K):
        s = 1e-9 * K.diagonal().mean() / M.diagonal().mean()                    # small shift: K alone may be singular
        lu = _factor(K + s * M)
        lam, Phi = spla.eigsh(K, nm, M, sigma=-s, OPinv=spla.LinearOperator(K.shape, lu.solve))
        o = np.argsort(lam)
        lam, Phi = lam[o], Phi[:, o]
        E = np.zeros((n, len(b)))
        E[b, np.arange(len(b))] = 1.0
        E -= (M @ Phi) @ Phi[b].T                                              # forces without the kept modes
        G = lu.solve(E)
        for _ in range(4):                                                     # removes the effect of the shift
            G = lu.solve(E + s * (M @ G))
            G -= Phi @ (Phi.T @ (M @ G))
        scale = K.diagonal().max() / M.diagonal().min()
    else:
        w, P = eigh(K, M)
        lam, Phi, scale = w[:nm], P[:, :nm], w[-1]
        rigid = w <= 1e-11 * scale
        if rigid[nm:].any():
            raise ValueError(f"the part has {int(rigid.sum())} rigid-body motions: keep at least as many modes")
        G = (P[:, nm:] / w[nm:]) @ P[b, nm:].T
    return np.where(lam <= 1e-11 * scale, 0.0, lam), Phi, G


def free_interface_cms(K, M, interface, n_modes, method="rubin", coordinates=None):
    """Free-interface component mode synthesis with residual flexibility.

    The retained free-interface modes Phi (M-orthonormal) are enriched by the RESIDUAL ATTACHMENT modes of the
    interface: the columns G_b, at the interface DOFs, of the flexibility of all modes that were left out.

    method "rubin" (Rubin 1975) keeps the inertia of the residual modes; "macneal" (MacNeal 1971) neglects it, so its mass
    matrix is zero for the interface (use `reduced_frequencies` or `CoupledModel.solve_modal`, which allow this).

    coordinates "interface": the amplitudes of the residual modes are exchanged for the interface displacements,
    zeta = G_bb^-1 (u_b - Phi_b eta).  The model can then be joined with `couple`, also with Craig-Bampton models.
    "residual" (default for "rubin"): coordinates [eta; zeta].  "macneal" always has interface coordinates: without the
    interface forces, which act through them, the model would be plain modal truncation.

    The part may float (singular K); n_modes must then include all rigid-body motions.  Dense or scipy sparse matrices."""
    if method not in ("rubin", "macneal"):
        raise ValueError("method must be 'rubin' or 'macneal'")
    if coordinates is None:
        coordinates = "residual" if method == "rubin" else "interface"
    if coordinates not in ("residual", "interface") or (method == "macneal" and coordinates == "residual"):
        raise ValueError("coordinates must be 'interface', or 'residual' with method 'rubin'")
    K, M = _mat(K), _mat(M)
    n = K.shape[0]
    b, _ = _split(n, interface)
    nm = int(min(n_modes, n))
    lam, Phi, G = _free_modes_and_flexibility(K, M, b, nm)
    omega, nb = np.sqrt(np.clip(lam, 0.0, None)), len(b)
    if coordinates == "residual":
        U, sv, _ = np.linalg.svd(G, full_matrices=False)                       # all modes kept: nothing is left over
        size = max(float(np.linalg.norm((Phi[b][:, lam > 0] / lam[lam > 0]) @ Phi[b][:, lam > 0].T, 2)) if (lam > 0).any() else 0.0,
                   float(sv.max(initial=0.0)), 1e-300)
        keep = sv > 1e-9 * size
        T = np.hstack([Phi, U[:, keep] * sv[keep]])
        Kr, Mr = T.T @ (K @ T), T.T @ (M @ T)
    else:
        Gbb = 0.5 * (G[b] + G[b].T)
        ev = np.linalg.eigvalsh(Gbb)
        if ev[0] <= 1e-13 * ev[-1]:
            raise ValueError("the modes that are left out give no flexibility to some interface DOFs: keep fewer modes or "
                             "use craig_bampton")
        S = np.linalg.inv(Gbb)
        Pb = Phi[b]
        T = np.hstack([G @ S, Phi - G @ (S @ Pb)])
        T[b] = np.hstack([np.eye(nb), np.zeros((nb, nm))])
        Kr = np.block([[S, -S @ Pb], [-Pb.T @ S, np.diag(lam) + Pb.T @ S @ Pb]])
        if method == "rubin":
            Mr = T.T @ (M @ T)
        else:
            Mr = np.zeros_like(Kr)
            Mr[nb:, nb:] = np.eye(nm)
    return FreeInterfaceModel(T, 0.5 * (Kr + Kr.T), 0.5 * (Mr + Mr.T), method, omega, b, nm, coordinates)


@dataclass
class InterfaceReducedModel:
    """Craig-Bampton model whose interface coordinates were replaced by characteristic constraint modes."""
    T: np.ndarray
    K: np.ndarray
    M: np.ndarray
    S: np.ndarray                # (n_b + n_m, n_keep + n_m) coordinate transformation
    omega_interface: np.ndarray  # frequencies of the interface (constraint-mode) eigenproblem [rad/s]
    n_interface_kept: int
    n_modes: int

    def expand(self, coords):
        return self.T @ _arr(coords)


def reduce_interface(cb, n_keep, groups=None):
    """Interface reduction by characteristic constraint modes (Castanier, Tan and Pierre 2001): solve the
    eigenproblem of the constraint-mode block, K_bb x = lambda M_bb x, keep the `n_keep` lowest, and replace the
    physical interface coordinates by their amplitudes. With n_keep = n_interface the model is unchanged
    (exact change of variables). Returns an InterfaceReducedModel; because the coordinates are no longer physical
    interface displacements it is used standalone, not with `couple`.

    `groups` (optional): a list of index arrays partitioning the interface coordinates, e.g. one per physical
    interface. Each group gets its own eigenproblem on its diagonal block (the LOCAL variant: block-diagonal S,
    interface groups reduced independently); `n_keep` is then an int (per group) or a list with one entry per
    group. Without `groups` the whole interface is reduced at once (the SYSTEM-level variant)."""
    nb, nm = cb.n_interface, cb.n_modes
    if groups is None:
        n_keep = int(min(n_keep, nb))
        lam, X = eigh(cb.K[:nb, :nb], cb.M[:nb, :nb])
        S = np.zeros((nb + nm, n_keep + nm))
        S[:nb, :n_keep] = X[:, :n_keep]
        S[nb:, n_keep:] = np.eye(nm)
        n_total = n_keep
    else:
        groups = [np.asarray(g, int) for g in groups]
        flat = np.sort(np.concatenate(groups))
        if not np.array_equal(flat, np.arange(nb)):
            raise ValueError("groups must partition the interface coordinates 0..n_interface-1 exactly once")
        keeps = [n_keep] * len(groups) if np.isscalar(n_keep) else list(n_keep)
        if len(keeps) != len(groups):
            raise ValueError("n_keep must be an int or have one entry per group")
        keeps = [int(min(k, len(g))) for k, g in zip(keeps, groups)]
        n_total = sum(keeps)
        S = np.zeros((nb + nm, n_total + nm))
        lam_all, col = [], 0
        for g, k in zip(groups, keeps):
            lam_g, X = eigh(cb.K[np.ix_(g, g)], cb.M[np.ix_(g, g)])
            S[np.ix_(g, np.arange(col, col + k))] = X[:, :k]
            lam_all.append(lam_g)
            col += k
        S[nb:, n_total:] = np.eye(nm)
        lam = np.concatenate(lam_all)
    K = S.T @ cb.K @ S
    M = S.T @ cb.M @ S
    return InterfaceReducedModel(cb.T @ S, 0.5 * (K + K.T), 0.5 * (M + M.T), S, np.sqrt(np.clip(lam, 0, None)),
                                 n_total, nm)
