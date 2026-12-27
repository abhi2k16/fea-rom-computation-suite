# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
hyper_reduction.py -- hyper-reduction for nonlinear ROMs: ECSW, DEIM/QDEIM, gappy reconstruction.

WHY. `intrusive_nonlinear_rom.IntrusiveNonlinearROM` projects the equations of motion onto a small
basis V, but every time step still calls the FULL-order internal force routine (all elements) and
then projects the result, so the cost per step stays proportional to the size of the finite
element model. Hyper-reduction removes that last full-order dependence: the nonlinear reduced force

    f_r(q) = V^T f_int(V q)

is approximated from a SMALL subset of the model, chosen offline.

TWO FAMILIES (both provided, neither replaces the other):

  * ECSW  (Energy-Conserving Sampling and Weighting, Farhat et al. 2014/2015). Keeps the reduced
    force as a weighted sum over a few ELEMENTS:   f_r(q) ~= sum_{e in E} w_e V_e^T f_e(V_e q).
    The weights come from a non-negative least squares fit to training states. Because it sums
    real element contributions with positive weights it preserves the structure of the model
    (symmetric tangent, positive-definite stiffness). Needs per-element force callbacks.

  * DEIM / QDEIM  (Chaturantabut & Sorensen 2010; Drmac & Gugercin 2016). Approximates the full
    nonlinear force vector f(u) from its values at a few interpolation DOFs using a POD basis of
    force snapshots:  f ~= U (P^T U)^-1 P^T f.  Works with any black-box force function that can be
    evaluated at selected rows, but does not by itself keep the reduced tangent symmetric.

`gappy_reconstruct()` is the general least-squares form (more sample points than basis vectors).

HONEST LIMITS.
  - Hyper-reduction is only as good as its training states: states far outside the training range
    can give large errors (check with `reduced_force_error()` on held-out states).
  - ECSW as implemented here is a standard Lawson-Hanson active-set NNLS with an early stop at a
    relative tolerance; very small tolerances select many elements and reduce the speed-up.
  - The speed-up exists only when `elem_force_fn` costs time proportional to the number of
    selected elements, which is how the callbacks in the tests are written.

This module never imports fea_engine. Callers pass plain arrays and callbacks (see the tests for a
fea_engine-based wiring).

References (methods in this module are adopted from):
  - S. Chaturantabut, D. C. Sorensen (2010), "Nonlinear model reduction via discrete empirical interpolation", SIAM J. Sci. Comput. 32(5)
  - Z. Drmac, S. Gugercin (2016), "A new selection operator for the discrete empirical interpolation method -- improved a priori error bound and extensions", SIAM J. Sci. Comput. 38(2)
  - C. Farhat, P. Avery, T. Chapman, J. Cortial (2014), "Dimensional reduction of nonlinear finite element dynamic models with finite rotations and energy-based mesh sampling and weighting for computational efficiency", Int. J. Numer. Meth. Engng 98(9)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
from scipy.linalg import qr, lu_factor, lu_solve

from .intrusive_nonlinear_rom import IntrusiveNonlinearROM


def _as_array(x):
    return np.asarray(x)


# ----------------------------------------------------------------------------- DEIM family
def deim_indices(U):
    """Greedy DEIM point selection for a force basis U (n x m, orthonormal columns preferred).

    Returns an integer array of m distinct row indices. The first point is the largest entry of
    the first basis vector; each next point is the largest entry of the residual of the next basis
    vector after interpolating it with the points chosen so far."""
    U = _as_array(U)
    n, m = U.shape
    idx = [int(np.argmax(np.abs(U[:, 0])))]
    for j in range(1, m):
        c = np.linalg.solve(U[np.ix_(idx, range(j))], U[idx, j])
        r = U[:, j] - U[:, :j] @ c
        idx.append(int(np.argmax(np.abs(r))))
    if len(set(idx)) != m:
        raise ValueError("DEIM selected a repeated point; the basis is probably rank-deficient")
    return np.array(idx, dtype=int)


def qdeim_indices(U):
    """QDEIM point selection (Drmac & Gugercin 2016): column-pivoted QR of U^T.

    Same output as `deim_indices` but it needs no sequential solves and usually gives a better
    conditioned interpolation matrix."""
    U = _as_array(U)
    _, _, piv = qr(U.T, mode="economic", pivoting=True)
    return np.array(piv[: U.shape[1]], dtype=int)


class DEIM:
    """Discrete empirical interpolation of a force vector from its values at a few DOFs.

    Parameters
    ----------
    U : (n, m) force basis (for example left singular vectors of force snapshots).
    method : "deim" (greedy) or "qdeim" (pivoted QR).

    Attributes
    ----------
    indices : (m,) selected rows.
    interp : (n, m) matrix U (P^T U)^-1, so that  f ~= interp @ f[indices].
    """

    def __init__(self, U, method="deim"):
        U = _as_array(U)
        if method == "deim":
            self.indices = deim_indices(U)
        elif method == "qdeim":
            self.indices = qdeim_indices(U)
        else:
            raise ValueError("method must be 'deim' or 'qdeim'")
        self.U = U
        self._lu = lu_factor(U[self.indices, :].T)
        self.interp = U @ np.linalg.inv(U[self.indices, :])
        self.method = method

    @classmethod
    def from_snapshots(cls, force_snapshots, n_points=None, energy=None, method="deim"):
        """Build the force basis by SVD of force snapshots (columns), then select points."""
        F = _as_array(force_snapshots)
        Us, s, _ = np.linalg.svd(F, full_matrices=False)
        if n_points is None:
            if energy is None:
                energy = 1.0 - 1e-10
            cum = np.cumsum(s**2) / np.sum(s**2)
            n_points = int(min(np.searchsorted(cum, energy) + 1, len(s)))
        return cls(Us[:, :n_points], method=method)

    def approximate(self, f_at_indices):
        """Approximate the full vector from its values at `self.indices`."""
        return self.interp @ _as_array(f_at_indices)

    def approximate_reduced(self, V, f_at_indices):
        """V^T f without ever forming the full f:  (V^T interp) @ f_P  (precompute for speed)."""
        return (_as_array(V).T @ self.interp) @ _as_array(f_at_indices)


def gappy_reconstruct(U, indices, f_at_indices):
    """Least-squares gappy-POD reconstruction  f ~= U argmin_c || f_P - U_P c ||  (len(indices) >= m)."""
    U = _as_array(U)
    c, *_ = np.linalg.lstsq(U[np.asarray(indices), :], _as_array(f_at_indices), rcond=None)
    return U @ c


# ----------------------------------------------------------------------------- ECSW
def _ecsw_lh(G, b, tol, cap, max_iter, w0=None):
    """Lawson-Hanson style active set with an early stop (the original `ecsw_weights` loop)."""
    n = G.shape[1]
    bn = np.linalg.norm(b)
    w = np.zeros(n)
    passive = []
    if w0 is not None:
        passive = [int(k) for k in np.flatnonzero(np.asarray(w0) > 0)][:cap]
        if passive:
            w[passive], *_ = np.linalg.lstsq(G[:, passive], b, rcond=None)
            if not np.all(w[passive] > 0):          # warm support infeasible: start cold
                w[:] = 0.0
                passive = []
    r = b - G @ w
    it = 0
    while np.linalg.norm(r) > tol * bn and len(passive) < cap and it < max_iter:
        it += 1
        grad = G.T @ r
        grad[passive] = -np.inf
        j = int(np.argmax(grad))
        if not np.isfinite(grad[j]) or grad[j] <= 1e-14 * np.linalg.norm(G.T @ b, np.inf):
            break
        passive.append(j)
        while True:
            s = np.zeros(n)
            s[passive], *_ = np.linalg.lstsq(G[:, passive], b, rcond=None)
            if np.all(s[passive] > 0):
                w = s
                break
            neg = [k for k in passive if s[k] <= 0]
            alpha = min(w[k] / (w[k] - s[k]) for k in neg if w[k] - s[k] != 0) if neg else 0.0
            w = w + alpha * (s - w)
            passive = [k for k in passive if w[k] > 1e-14]
            w[[k for k in range(n) if k not in passive]] = 0.0
            if not passive:
                break
        r = b - G @ w
    return w, it


def _ecsw_greedy(G, b, tol, cap, max_iter, w0=None):
    """Greedy selection with a small NNLS on the chosen set at every step (Lepage et al. 2026, Alg. 1)."""
    from scipy.optimize import nnls
    n = G.shape[1]
    bn = np.linalg.norm(b)
    active = []
    w = np.zeros(n)
    if w0 is not None:
        active = [int(k) for k in np.flatnonzero(np.asarray(w0) > 0)][:cap]
        if active:
            w[active], _ = nnls(G[:, active], b)
            active = [k for k in active if w[k] > 0]
    r = b - G @ w
    it = 0
    while np.linalg.norm(r) > tol * bn and len(active) < cap and it < max_iter:
        it += 1
        grad = G.T @ r
        grad[active] = -np.inf
        j = int(np.argmax(grad))
        if not np.isfinite(grad[j]) or grad[j] <= 0:
            break
        active.append(j)
        x, _ = nnls(G[:, active], b)
        w = np.zeros(n)
        w[active] = x
        active = [k for k in active if w[k] > 0]
        r = b - G @ w
    return w, it


def ecsw_weights(G, b, tol=1e-6, max_elements=None, *, method="lh", max_iterations=None, w0=None,
                 snapshot_stride=1, block=None):
    """Sparse non-negative weights w >= 0 with  || G w - b || <= tol * ||b||  (early stop at the tolerance,
    which is what keeps the selected set small).

    Parameters
    ----------
    G : (n_rows, n_elem) training matrix; column e holds element e's reduced force contributions
        stacked over all training states.
    b : (n_rows,) the exact target (sum of all columns for ECSW, i.e. weights of one reproduce it).
    tol : relative residual at which to stop adding elements.
    max_elements : optional cap on the number of selected elements.
    method : "lh" (default, unchanged behaviour: Lawson-Hanson active set, least squares re-solved at each
        step), "greedy" (select by largest correlation, then a small NNLS on the chosen set each step; Lepage
        et al. 2026, Alg. 1), or "qr" (same positive-moment fit as `EmpiricalCubature`, with an incrementally
        updated thin QR instead of re-solving least squares; much faster for many selected elements).
        Different methods can select different supports. Check `info`.
    max_iterations : cap on selection steps ("lh", "greedy"). Default 5 n + 50, as before. Ignored by "qr".
    w0 : (n_elem,) weights of an earlier fit; its support is the starting set ("lh", "greedy"). The result
        is a valid solution either way but is not required to equal the cold-start one.
    snapshot_stride, block : fit on every `snapshot_stride`-th training snapshot, where the rows of G come in
        blocks of `block` (= r, the reduced dimension). The reported residual is always measured on ALL rows.

    Returns
    -------
    w : (n_elem,) weights (zero for unselected elements)
    info : dict with 'residual' (relative, all rows), 'n_selected', 'iterations', 'method', 'seconds' and
        'converged' (True if the residual on the fitted rows is within `tol`).

    A `RuntimeWarning` is given when the tolerance is not reached for a reason the caller did not choose. The
    usual one: near 1e-8 the gradient sinks to round-off and method "lh" stops. No warning is given when the
    caller's own `max_elements` or `max_iterations` ended the search; 'converged' is then False.
    """
    import time
    import warnings
    t0 = time.perf_counter()
    G = _as_array(G).astype(float)
    b = _as_array(b).astype(float)
    n = G.shape[1]
    bn = np.linalg.norm(b)
    if method not in ("lh", "greedy", "qr"):
        raise ValueError("method must be 'lh', 'greedy' or 'qr'")
    if bn == 0:
        return np.zeros(n), dict(residual=0.0, n_selected=0, iterations=0, method=method, seconds=0.0,
                                 converged=True)
    Gf, bf = G, b
    if snapshot_stride != 1:
        if block is None or snapshot_stride < 1 or G.shape[0] % block:
            raise ValueError("snapshot_stride needs block = r with n_rows a multiple of r, and stride >= 1")
        keep = np.concatenate([np.arange(k * block, (k + 1) * block)
                               for k in range(0, G.shape[0] // block, int(snapshot_stride))])
        Gf, bf = G[keep], b[keep]
    bfn = np.linalg.norm(bf)
    cap = n if max_elements is None else int(max_elements)
    max_iter = 5 * n + 50 if max_iterations is None else int(max_iterations)
    fallback = None
    if method == "qr":
        if w0 is not None:
            raise ValueError("w0 is supported for method 'lh' and 'greedy' only")
        from .cubature import _select_points
        try:
            active, alpha, it = _select_points(Gf, tol * bfn, min(cap, Gf.shape[0]), rhs=bf)
            w = np.zeros(n)
            w[active] = alpha
        except RuntimeError as exc:          # dependent column: fall back to the reference path
            fallback = str(exc)
            w, it = _ecsw_lh(Gf, bf, tol, cap, max_iter)
    elif method == "greedy":
        w, it = _ecsw_greedy(Gf, bf, tol, cap, max_iter, w0)
    else:
        w, it = _ecsw_lh(Gf, bf, tol, cap, max_iter, w0)
    r = b - G @ w
    info = dict(residual=float(np.linalg.norm(r) / bn), n_selected=int(np.count_nonzero(w)), iterations=int(it),
                method=method, seconds=time.perf_counter() - t0)
    fit_residual = float(np.linalg.norm(bf - Gf @ w) / bfn) if bfn > 0 else 0.0
    info["converged"] = bool(fit_residual <= tol * (1.0 + 1e-9))
    if fallback:
        info["fallback"] = "lh: " + fallback
    own_limit = ((max_elements is not None and info["n_selected"] >= cap)
                 or (max_iterations is not None and method != "qr" and it >= max_iter))
    if not info["converged"] and not own_limit:
        hint = ' Try method="greedy" or "qr", or a larger tolerance.' if method == "lh" else " Try a larger tolerance."
        warnings.warn(f"ecsw_weights: the fit stopped at a relative residual of {fit_residual:.1e}, above the "
                      f"requested tolerance {tol:.1e} ({info['n_selected']} elements selected)." + hint,
                      RuntimeWarning, stacklevel=2)
    return w, info


def ecsw_training_matrix(V, snapshots, elem_dofs, elem_force_fn):
    """Build (G, b) for `ecsw_weights`.

    Parameters
    ----------
    V : (n_dof, r) basis.
    snapshots : (n_dof, n_snap) full-order states (columns) at which the force is sampled.
    elem_dofs : list of integer arrays; global DOFs of each element (length n_elem).
    elem_force_fn : callable(e, u_local) -> (len(elem_dofs[e]),) element internal force.
    """
    V = _as_array(V)
    S = _as_array(snapshots)
    n_elem = len(elem_dofs)
    r = V.shape[1]
    G = np.zeros((S.shape[1] * r, n_elem))
    for k in range(S.shape[1]):
        u = S[:, k]
        for e in range(n_elem):
            g = np.asarray(elem_dofs[e])
            fe = _as_array(elem_force_fn(e, u[g]))
            G[k * r:(k + 1) * r, e] = V[g, :].T @ fe
    return G, G.sum(axis=1)


def _uniform_dofs(elem_dofs):
    """(E, ndof) integer array from a list of equal-length DOF arrays, or ValueError."""
    try:
        D = np.asarray([np.asarray(g) for g in elem_dofs], dtype=np.int64)
    except ValueError:
        D = None
    if D is None or D.ndim != 2:
        raise ValueError("the batched routes need every element to have the same number of DOFs "
                         "(elem_dofs must stack into an (n_elem, ndof) array)")
    return D


def ecsw_training_matrix_batched(V, snapshots, elem_dofs, elem_forces_fn):
    """`ecsw_training_matrix` with ONE callback call per snapshot instead of one per element and snapshot.

    elem_forces_fn : callable(elements, U_local) -> (len(elements), ndof) element internal forces, where
        `elements` is an integer array of element numbers and `U_local[k]` the local displacement of
        `elements[k]` (rows ordered like `elem_dofs`). For a fea_engine system this is
        ``lambda e, U: fes.element_forces_local(e, U, mat, vectorized=True)``.
    Returns the same (G, b) as the per-element version (equal to rounding, about 1e-15 relative)."""
    V = _as_array(V)
    S = _as_array(snapshots)
    D = _uniform_dofs(elem_dofs)
    n_elem, r = D.shape[0], V.shape[1]
    everything = np.arange(n_elem)
    Vd = V[D, :]                                           # (E, ndof, r)
    G = np.zeros((S.shape[1] * r, n_elem))
    for k in range(S.shape[1]):
        F = _as_array(elem_forces_fn(everything, S[D, k]))
        if F.shape != D.shape:
            raise ValueError(f"elem_forces_fn returned shape {F.shape}, expected {D.shape}")
        G[k * r:(k + 1) * r, :] = np.einsum("enr,en->re", Vd, F)
    return G, G.sum(axis=1)


class ECSW:
    """Hyper-reduced reduced internal force from a weighted element subset.

    Build with `ECSW.fit(...)`; evaluate with `reduced_force(q)` (and `reduced_tangent(q)` if an
    element tangent callback was given). Only the selected elements are evaluated.
    """

    def __init__(self, V, elem_dofs, elem_force_fn, weights, elem_tangent_fn=None, info=None, *,
                 elem_forces_fn=None, elem_tangents_fn=None, state_batched=False, reduced_forces_fn=None):
        """elem_forces_fn / elem_tangents_fn (keyword-only, optional): batched callbacks
        ``fn(elements, U_local) -> (E, ndof)`` / ``(E, ndof, ndof)``. When given, `reduced_force` /
        `reduced_tangent` evaluate all selected elements in one call (elem_force_fn / elem_tangent_fn may then be
        None). The per-element callbacks keep working and take precedence only when no batched one is given.

        state_batched (keyword-only): if True the batched callbacks take U_local (E, ndof, b) and return
        (E, ndof, b) / (E, ndof, ndof, b), one call for b reduced states. Default False: callbacks are
        unchanged and a (r, B) batch of states is evaluated column by column.

        reduced_forces_fn (keyword-only, optional): ``fn(elements, weights, Q) -> (r, B)`` returning the
        weighted reduced force of the selected elements/points for a column batch ``Q`` (r, B) directly, for
        problems whose element dependence on the reduced state has structure the generic element-DOF path
        cannot use (for example every point depending on all r coordinates). It takes precedence in
        `reduced_force`; the tangent is unaffected. ``elements`` are the selected indices and ``weights`` their
        positive weights, in the same order."""
        self.reduced_forces_fn = reduced_forces_fn
        self.state_batched = bool(state_batched)
        self.V = _as_array(V)
        self.weights = _as_array(weights)
        self.elements = np.flatnonzero(self.weights > 0)
        self._dofs = [np.asarray(elem_dofs[e]) for e in self.elements]
        self._w = self.weights[self.elements]
        self._Ve = [self.V[g, :] for g in self._dofs]
        self.elem_force_fn = elem_force_fn
        self.elem_tangent_fn = elem_tangent_fn
        self.elem_forces_fn = elem_forces_fn
        self.elem_tangents_fn = elem_tangents_fn
        self.n_total = len(elem_dofs)
        self.info = info or {}
        self._Vstack = None
        if elem_forces_fn is not None or elem_tangents_fn is not None:
            self._Vstack = self.V[_uniform_dofs(self._dofs), :] if len(self._dofs) else np.empty((0, 0, self.V.shape[1]))

    @classmethod
    def fit(cls, V, snapshots, elem_dofs, elem_force_fn, elem_tangent_fn=None, tol=1e-6, max_elements=None,
            **selection):
        """`selection` options go to `ecsw_weights` (method, max_iterations, w0, snapshot_stride); `block` is set
        to the number of basis vectors."""
        G, b = ecsw_training_matrix(V, snapshots, elem_dofs, elem_force_fn)
        selection.setdefault("block", _as_array(V).shape[1])
        w, info = ecsw_weights(G, b, tol=tol, max_elements=max_elements, **selection)
        return cls(V, elem_dofs, elem_force_fn, w, elem_tangent_fn, info)

    @classmethod
    def fit_batched(cls, V, snapshots, elem_dofs, elem_forces_fn, elem_tangents_fn=None, tol=1e-6,
                    max_elements=None, **selection):
        """`fit` with batched callbacks (see `ecsw_training_matrix_batched`); the returned ECSW evaluates its
        selected elements in one call per reduced force / tangent."""
        G, b = ecsw_training_matrix_batched(V, snapshots, elem_dofs, elem_forces_fn)
        selection.setdefault("block", _as_array(V).shape[1])
        w, info = ecsw_weights(G, b, tol=tol, max_elements=max_elements, **selection)
        return cls(V, elem_dofs, None, w, None, info, elem_forces_fn=elem_forces_fn,
                   elem_tangents_fn=elem_tangents_fn)

    @property
    def n_selected(self):
        return len(self.elements)

    def _chunks(self, B, chunk):
        step = B if not chunk else max(1, int(chunk))
        return [slice(i, min(i + step, B)) for i in range(0, B, step)]

    def reduced_force(self, q, chunk=None):
        """Reduced force. A 1-D `q` (r,) returns (r,). A column batch `q` (r, B) returns (r, B), column k
        equal to ``reduced_force(q[:, k])``. `chunk` bounds how many columns are evaluated at once.

        With ``state_batched=True`` the batched element callback is called once per chunk with
        U_local (E, ndof, b) and must return (E, ndof, b); otherwise a batch is a loop over columns."""
        q = _as_array(q)
        if self.reduced_forces_fn is not None:
            Q = q if q.ndim == 2 else q[:, None]
            out = np.zeros((self.V.shape[1], Q.shape[1]))
            for s in self._chunks(Q.shape[1], chunk):
                F = _as_array(self.reduced_forces_fn(self.elements, self._w, Q[:, s]))
                if F.shape != (self.V.shape[1], Q[:, s].shape[1]):
                    raise ValueError(f"reduced_forces_fn returned {F.shape}, expected {(self.V.shape[1], Q[:, s].shape[1])}")
                out[:, s] = F
            return out if q.ndim == 2 else out[:, 0]
        if q.ndim == 2:
            out = np.zeros((self.V.shape[1], q.shape[1]))
            for s in self._chunks(q.shape[1], chunk):
                if self.state_batched and self.elem_forces_fn is not None and len(self.elements):
                    U = np.einsum("enr,rb->enb", self._Vstack, q[:, s])
                    F = _as_array(self.elem_forces_fn(self.elements, U))
                    if F.shape != U.shape:
                        raise ValueError(f"state-batched elem_forces_fn returned {F.shape}, expected {U.shape}")
                    out[:, s] = np.einsum("e,enr,enb->rb", self._w, self._Vstack, F, optimize=True)
                else:
                    for k in range(s.start, s.stop):
                        out[:, k] = self._force_one(q[:, k])
            return out
        return self._force_one(q)

    def _force_one(self, q):
        if self.elem_forces_fn is not None:
            if len(self.elements) == 0:
                return np.zeros(self.V.shape[1])
            if self.state_batched:
                return ECSW.reduced_force(self, q[:, None])[:, 0]
            F = _as_array(self.elem_forces_fn(self.elements, self._Vstack @ q))
            return np.einsum("e,enr,en->r", self._w, self._Vstack, F)
        f = np.zeros(self.V.shape[1])
        for e, wv, Ve in zip(self.elements, self._w, self._Ve):
            f += wv * (Ve.T @ _as_array(self.elem_force_fn(int(e), Ve @ q)))
        return f

    def reduced_tangent(self, q, chunk=None):
        """Reduced tangent. 1-D `q` returns (r, r); a column batch (r, B) returns (B, r, r). Storage is
        B r^2 numbers, so use `chunk` to bound the element-level intermediate (E ndof^2 chunk)."""
        q = _as_array(q)
        if q.ndim == 2:
            r, B = q.shape
            out = np.zeros((B, r, r))
            for s in self._chunks(B, chunk):
                if self.state_batched and self.elem_tangents_fn is not None and len(self.elements):
                    U = np.einsum("enr,rb->enb", self._Vstack, q[:, s])
                    Ke = _as_array(self.elem_tangents_fn(self.elements, U))
                    out[s] = np.einsum("e,enr,enmb,ems->brs", self._w, self._Vstack, Ke, self._Vstack,
                                       optimize=True)
                else:
                    for k in range(s.start, s.stop):
                        out[k] = self._tangent_one(q[:, k])
            return out
        return self._tangent_one(q)

    def _tangent_one(self, q):
        if self.elem_tangents_fn is not None:
            q = _as_array(q)
            if len(self.elements) == 0:
                return np.zeros((self.V.shape[1],) * 2)
            if self.state_batched:
                return ECSW.reduced_tangent(self, q[:, None])[0]
            Ke = _as_array(self.elem_tangents_fn(self.elements, self._Vstack @ q))
            return np.einsum("e,enr,enm,ems->rs", self._w, self._Vstack, Ke, self._Vstack, optimize=True)
        if self.elem_tangent_fn is None:
            raise RuntimeError("ECSW was built without elem_tangent_fn")
        q = _as_array(q)
        K = np.zeros((self.V.shape[1],) * 2)
        for e, wv, Ve in zip(self.elements, self._w, self._Ve):
            K += wv * (Ve.T @ _as_array(self.elem_tangent_fn(int(e), Ve @ q)) @ Ve)
        return K


def reduced_force_error(ecsw, full_reduced_force_fn, q_test):
    """Relative error of the hyper-reduced reduced force at held-out reduced states `q_test` (rows).

    full_reduced_force_fn(q) must return V^T f_int(V q) with the FULL model."""
    errs = []
    for q in np.atleast_2d(q_test):
        ref = _as_array(full_reduced_force_fn(q))
        errs.append(np.linalg.norm(ecsw.reduced_force(q) - ref) / max(np.linalg.norm(ref), 1e-300))
    return np.array(errs)


class HyperReducedNonlinearROM(IntrusiveNonlinearROM):
    """`IntrusiveNonlinearROM` whose reduced internal force/tangent come from an ECSW element subset.

    All integrators of the parent class (`integrate_rk4`, `integrate_solve_ivp`,
    `integrate_newton_newmark`, ...) work unchanged because they call `reduced_internal_force()` /
    `reduced_tangent()`, which are overridden here.

    Parameters
    ----------
    V, M, C, load_fn : as for `IntrusiveNonlinearROM`.
    K0 : (n_dof, n_dof) full zero-state tangent. Used ONCE to build the linear reduced stiffness
        `K_r` (an offline cost).
    ecsw : a fitted `ECSW`.
    """

    def __init__(self, V, M, C, load_fn, K0, ecsw):
        K0 = _as_array(K0)
        super().__init__(V, M, C, internal_force_fn=lambda u: np.zeros(K0.shape[0]), load_fn=load_fn,
                         tangent_fn=lambda u: K0)
        self.ecsw = ecsw

    def reduced_internal_force(self, q):
        return self.ecsw.reduced_force(q)

    def reduced_tangent(self, q):
        return self.ecsw.reduced_tangent(q)


# ----------------------------------------------------------------------------- cost estimate (first estimate only)
def _ncr(n, k):
    from math import comb
    return comb(n, k)


def polynomial_ops(r, degree=3, batch=1, form="unique"):
    """Arithmetic operations (multiplications + additions, no fused multiply-add credit) for one evaluation of a
    polynomial reduced force of the given degree at `batch` reduced states.

    form="tensor": the dense r^(d+1) tensor contracted one index at a time, as in Lepage et al. (2026) §4.1.1.
        For degree 2 this is exactly 2 b r^3 + b r^2 - b r.
    form="unique": one dense coefficient block per degree k = 1..d with C(r+k-1, k) columns (unique monomials),
        applied to the monomial vector; the monomials are built by one multiplication each (k >= 2). This is the
        form timed in `examples/cubature_online.py` (degree 3).

    These are OPERATION counts, not timings."""
    r, d, b = int(r), int(degree), int(batch)
    if r < 1 or d < 1 or b < 1:
        raise ValueError("r, degree and batch must be positive")
    if form == "tensor":
        mults = sum(r ** k for k in range(2, d + 2))
        outputs = sum(r ** k for k in range(1, d + 1))
        return b * (2 * mults - outputs)
    if form == "unique":
        ops = 0
        for k in range(1, d + 1):
            n_k = _ncr(r + k - 1, k)
            ops += 2 * r * n_k - r + (n_k if k >= 2 else 0)
        return b * ops
    raise ValueError("form must be 'tensor' or 'unique'")


def hyper_reduced_ops(r, m, batch=1, products=None, pointwise=0.0):
    """Operation count for one hyper-reduced evaluation at `batch` states: a sum of dense products plus
    pointwise work at the m retained points.

    products : list of (rows, cols) dense matrices applied to a vector per state (2 rows cols - rows operations
        each). Default: the six (m, r) and two (r, m) products of Lepage et al. (2026), §4.1.2.
    pointwise : operations per retained point per state (element-wise products and sums).

    This is a component count. The paper's closed form 16 b r m - b r (`lepage_quadratic_ops`) has different
    low-order terms; use that one to reproduce the paper."""
    r, m, b = int(r), int(m), int(batch)
    if products is None:
        products = [(m, r)] * 6 + [(r, m)] * 2
        pointwise = 2.0 if pointwise == 0.0 else pointwise
    return b * (sum(2 * a * c - a for a, c in products) + pointwise * m)


def lepage_quadratic_ops(r, m, batch=1):
    """The paper's closed forms (Table 1): (tensor ROM, hyper-reduction) = (2 b r^3 + b r^2 - b r, 16 b r m - b r)."""
    b = int(batch)
    return 2 * b * r ** 3 + b * r ** 2 - b * r, 16 * b * r * m - b * r


def lepage_crossover(r):
    """Largest m for which the paper's hyper-reduction count does not exceed the quadratic tensor count:
    floor(r (2 r + 1) / 16). The batch size cancels."""
    return (int(r) * (2 * int(r) + 1)) // 16


def panel_cubic_products(r, m):
    """Dense products and pointwise count of the retained-point force of `examples/cubature_online.py`
    (Marguerre panel: two (m, r) displacement gathers, the (3m, r(r+1)/2) quadratic stress block, the (3m, r)
    linear stress block, the (r, r) linear stiffness and two (r, m) projections). About 20 pointwise operations
    per point is an estimate by inspection of that routine, not a measurement."""
    n2 = r * (r + 1) // 2
    return [(m, r)] * 2 + [(3 * m, n2), (3 * m, r), (r, r)] + [(r, m)] * 2, 20.0


def crossover_points(polynomial, hyper_fn, m_max=10 ** 7):
    """Largest integer m with hyper_fn(m) <= polynomial (0 if even m = 1 is dearer). hyper_fn is increasing in m."""
    lo, hi = 0, int(m_max)
    if hyper_fn(1) > polynomial:
        return 0
    if hyper_fn(hi) <= polynomial:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if hyper_fn(mid) <= polynomial:
            lo = mid
        else:
            hi = mid
    return lo


def time_evaluation(fn, Q, repeats=7, min_seconds=0.05):
    """Median wall time (seconds) of `fn(Q)` over `repeats` blocks, after one warm-up call. Each block repeats the
    call until `min_seconds` has elapsed and reports the mean per call. Returns (seconds per call, seconds per
    state), where the number of states is Q.shape[1] for a 2-D Q and 1 for a 1-D Q. One machine, one moment."""
    import time
    Q = np.asarray(Q)
    n_states = Q.shape[1] if Q.ndim == 2 else 1
    fn(Q)
    blocks = []
    for _ in range(int(repeats)):
        n, t0 = 0, time.perf_counter()
        while True:
            fn(Q)
            n += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= min_seconds:
                break
        blocks.append(elapsed / n)
    t = float(np.median(blocks))
    return t, t / n_states


def compare_evaluation_cost(polynomial_ops_count, hyper_ops_count, polynomial_seconds=None, hyper_seconds=None,
                            tie=0.10):
    """Predicted against measured winner for polynomial/tensor and hyper-reduced evaluation.

    Returns a dict: `ops_ratio` (hyper / polynomial operations), `predicted` ('polynomial' or 'hyper-reduced'),
    and, when both times are given, `time_ratio`, `measured` ('polynomial', 'hyper-reduced' or 'tie' when the
    times are within `tie` of each other) and `agreement` ('agree', 'tie' or 'MISMATCH'). Operation counts are a
    first estimate; the measured result decides."""
    ratio = hyper_ops_count / polynomial_ops_count
    out = dict(ops_ratio=float(ratio), predicted="polynomial" if ratio > 1 else "hyper-reduced")
    if polynomial_seconds is not None and hyper_seconds is not None:
        tr = hyper_seconds / polynomial_seconds
        measured = "tie" if abs(tr - 1) <= tie else ("polynomial" if tr > 1 else "hyper-reduced")
        out.update(time_ratio=float(tr), measured=measured,
                   agreement="tie" if measured == "tie" else ("agree" if measured == out["predicted"] else "MISMATCH"))
    return out
