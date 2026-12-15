# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
validation.py -- one standard way to check ANY reduced model against its full-order model.

Every method in this package reports accuracy in its own way. This module gives a single,
method-agnostic report: hand it two callables (the reduced predictor and the full-order predictor)
and a list of held-out test inputs (loads, parameters, excitations, ...) and it returns errors,
timing and speed-up, and a pass/fail against a tolerance you choose.

  * `validate_rom(rom_predict, fom_predict, test_inputs, tol=None)`  -> `ValidationReport`
  * `convergence_study(build_rom, sizes, fom_predict, test_inputs)`   -> error versus reduced size
  * `select_basis_size(study, tol)`                                   -> smallest size meeting `tol`

Predictors return arrays of any shape (a displacement vector, a time history, a frequency response,
complex values are fine); the error is the relative 2-norm of the difference by default.

Model-design tools (Oliver, Caicedo, Huespe, Hernandez and Roubin 2017, Section 5; roadmap Wave 19, item 169):

  * `apriori_projection_error(snapshots, basis, sizes)`  -> per-snapshot projection error versus basis size, maximum
    over the snapshots (their Eqs. 69-70), optionally per row block (domain); needs no reduced model
  * `time_integrated_error(y_rom, y_ref, t)`             -> int ||y_rom - y_ref|| dt / int ||y_ref|| dt (their Eq. 71);
    also available as `norm="rel_time"` in `validate_rom` / `convergence_study`
  * `hyper_reduction_curve(G, b, tolerances, solver)`    -> selected points and training residual per tolerance, for
    ECSW or any solver with the same signature
  * `convergence_study(..., timing=True)`                -> error and speed-up versus size (reduced modes, or
    integration points with the mode count fixed)
  * `plateau_size(study)`                                -> smallest size after which the error stays within a band of
    its minimum (their "Optimal Quadrature Number")
  * `design_abacus(mode_study, point_studies, tol)`      -> admissible error -> modes -> points and expected speed-up
    (their Section 5.3)

Honest limits: the report is only as meaningful as the test inputs. Use inputs that were NOT used for
training, and include a few outside the training range to see extrapolation behaviour; the report
does not know what is inside or outside the training set.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
# References (methods in this module are adopted from):
#   - J. Oliver, M. Caicedo, A. E. Huespe, J. A. Hernandez, E. Roubin (2017), "Reduced order modeling strategies for
#     computational multiscale fracture", Comput. Methods Appl. Mech. Engrg. 313, 560-595 (Section 5, Eqs. 69-71)
from dataclasses import dataclass, field
import time
import numpy as np


def _err(a, b, norm):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"predictions must have the same shape, got {a.shape} and {b.shape}")
    d = np.linalg.norm((a - b).ravel())
    n = np.linalg.norm(b.ravel())
    if norm == "rel_l2":
        return d / n if n > 0 else d
    if norm == "abs_l2":
        return d
    if norm == "rel_time":
        return time_integrated_error(a, b)
    if norm == "rel_max":
        m = np.max(np.abs(b))
        return np.max(np.abs(a - b)) / m if m > 0 else np.max(np.abs(a - b))
    raise ValueError("norm must be 'rel_l2', 'abs_l2', 'rel_max' or 'rel_time'")


@dataclass
class ValidationReport:
    errors: np.ndarray
    norm: str
    tol: float = None
    t_fom: float = float("nan")
    t_rom: float = float("nan")
    worst_index: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def mean(self):
        return float(np.mean(self.errors))

    @property
    def median(self):
        return float(np.median(self.errors))

    @property
    def max(self):
        return float(np.max(self.errors))

    @property
    def speedup(self):
        return self.t_fom / self.t_rom if self.t_rom > 0 else float("inf")

    @property
    def passed(self):
        return None if self.tol is None else bool(self.max <= self.tol)

    def summary(self):
        s = (f"{len(self.errors)} test cases, {self.norm}: mean {self.mean:.3e}, median {self.median:.3e}, "
             f"max {self.max:.3e} (case {self.worst_index})")
        if not np.isnan(self.t_fom):
            s += f"; FOM {1e3 * self.t_fom:.3g} ms, ROM {1e3 * self.t_rom:.3g} ms, speed-up {self.speedup:.3g}x"
        if self.tol is not None:
            s += f"; tolerance {self.tol:.1e}: {'PASS' if self.passed else 'FAIL'}"
        return s

    def as_table(self):
        return {"case": list(range(len(self.errors))), "error": [float(e) for e in self.errors]}


def validate_rom(rom_predict, fom_predict, test_inputs, tol=None, norm="rel_l2", timing=True):
    """Compare a reduced predictor with the full-order predictor over held-out inputs.

    rom_predict, fom_predict : callable(x) -> array (same shape for the same x)
    test_inputs : iterable of inputs x
    tol : optional pass/fail threshold on the MAXIMUM error
    timing : also time both predictors (mean wall time per call)
    """
    xs = list(test_inputs)
    if not xs:
        raise ValueError("test_inputs is empty")
    errs, tf, tr = [], [], []
    for x in xs:
        t0 = time.perf_counter(); ref = fom_predict(x); tf.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); app = rom_predict(x); tr.append(time.perf_counter() - t0)
        errs.append(_err(app, ref, norm))
    errs = np.array(errs)
    rep = ValidationReport(errs, norm, tol, float(np.mean(tf)) if timing else float("nan"),
                           float(np.mean(tr)) if timing else float("nan"), int(np.argmax(errs)))
    if not np.all(np.isfinite(errs)):
        rep.extra["warning"] = "non-finite errors: a predictor returned NaN/inf"
    return rep


def convergence_study(build_rom, sizes, fom_predict, test_inputs, norm="rel_l2", timing=False):
    """Error versus reduced size. `build_rom(size)` must return a predictor callable(x).

    `size` can be the number of modes, or, with the modes fixed inside `build_rom`, the number of integration points
    of a hyper-reduced model (Oliver et al. 2017, Fig. 8). With `timing=True` the predictors are timed and the
    speed-up of each size is recorded (mean wall time per call, full order over reduced).

    Returns dict(sizes, max, mean, reports) and, with timing, also `speedup`. Use it to see whether more modes
    actually help."""
    xs = list(test_inputs)
    out = dict(sizes=list(sizes), max=[], mean=[], reports=[])
    if timing:
        out["speedup"] = []
    for r in sizes:
        rep = validate_rom(build_rom(r), fom_predict, xs, norm=norm, timing=timing)
        out["max"].append(rep.max); out["mean"].append(rep.mean); out["reports"].append(rep)
        if timing:
            out["speedup"].append(rep.speedup)
    return out


def select_basis_size(study, tol, use="max"):
    """Smallest size in a `convergence_study` whose error (`use` = 'max' or 'mean') is <= tol.

    Returns None if no tested size reaches the tolerance (never extrapolates)."""
    for r, e in zip(study["sizes"], study[use]):
        if e <= tol:
            return r
    return None


# ----------------------------------------------------------------------------- 
def effective_speedup(n_queries, t_online, t_offline, t_full):
    """Effective speed-up SP_M = (M t_online + t_offline) -> M t_full / (M t_online + t_offline): the offline
    (training, basis and hyper-reduction) cost is charged against the M online queries, so a ROM that is fast per
    query but expensive to build is not credited with its raw per-query ratio. Returns inf only if both online and
    offline times are zero."""
    cost = n_queries * t_online + t_offline
    return float("inf") if cost == 0 else float(n_queries * t_full / cost)


def break_even_queries(t_online, t_offline, t_full):
    """Smallest number of queries at which the ROM (online + offline) is cheaper than the full model; None if the
    ROM is not faster per query."""
    if t_full <= t_online:
        return None
    return int(np.ceil(t_offline / (t_full - t_online)))


def compare_bases(bases, fom_predict, make_predictor, test_inputs, offline_times=None, norm="rel_l2",
                  n_queries=None):
    """Compare several reduced bases (or any reduced models) on the SAME held-out inputs.

    bases : dict name -> object; `make_predictor(obj)` must return a callable(x) -> array.
    offline_times : optional dict name -> seconds spent building that model (training solves, SVD, ...), used for
        the effective speed-up and break-even count.
    Returns dict name -> dict(size, max, mean, t_online, t_fom, speedup, effective_speedup, break_even); size is
    `obj.shape[1]` if it has a shape, else None. Nothing is ranked: read the rows.
    """
    xs = list(test_inputs)
    out = {}
    for name, obj in bases.items():
        rep = validate_rom(make_predictor(obj), fom_predict, xs, norm=norm, timing=True)
        off = 0.0 if offline_times is None else float(offline_times.get(name, 0.0))
        nq = len(xs) if n_queries is None else n_queries
        out[name] = dict(size=getattr(obj, "shape", (None, None))[1], max=rep.max, mean=rep.mean,
                         t_online=rep.t_rom, t_fom=rep.t_fom, speedup=rep.speedup,
                         effective_speedup=effective_speedup(nq, rep.t_rom, off, rep.t_fom),
                         break_even=break_even_queries(rep.t_rom, off, rep.t_fom))
    return out


# ----------------------------------------------------------------------------- model design (item 169)
def _inner_weights(basis, weights, M):
    if M is not None:
        return None, _np_array(M)
    if weights is not None:
        return _np_array(weights).ravel(), None
    if getattr(basis, "mass_weighted", False) and getattr(basis, "M", None) is not None:
        return None, _np_array(basis.M)
    w = getattr(basis, "weights", None)
    if w is not None:
        return _np_array(w).ravel(), None
    return None, None


def _np_array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def apriori_projection_error(snapshots, basis, sizes=None, weights=None, M=None, rows=None):
    """A-priori (offline) consistency error of a basis: for each basis size n and each snapshot x_i,

        e_i(n) = ||x_i - P_n x_i|| / ||x_i||,      P_n = the orthogonal projection onto the first n basis vectors,

    and its maximum over the snapshots (Oliver et al. 2017, Eqs. 69-70). No reduced model is built.

    Parameters
    ----------
    snapshots : (n_rows, n_snapshots) array.
    basis : (n_rows, r) array or an object with `.V` (PodBasis, PartitionedPodBasis, ...). Columns are taken as nested
        prefixes, so order them by importance (POD order).
    sizes : iterable of basis sizes to test (default 1..r).
    weights, M : inner product: a positive per-row weight vector, or a symmetric positive definite matrix. Default: the
        basis's own (`M` of a mass-weighted PodBasis, `weights` of a PartitionedPodBasis), else Euclidean. The
        projection is orthogonal in this inner product (computed through the Gram matrix, so the basis need not be
        orthonormal).
    rows : optional dict name -> row indices. Also report the error restricted to these rows (the projection stays
        global), as the per-domain errors of the paper. With a matrix `M`, the row error uses the diagonal block
        M[rows, rows].

    Returns
    -------
    dict(sizes, max, mean, per_snapshot ((len(sizes), n_snapshots) array), by_rows (dict name -> list of max errors)).
    A zero snapshot has error 0.
    """
    X = _np_array(snapshots)
    if X.ndim != 2:
        raise ValueError("snapshots must be 2-D (n_rows, n_snapshots)")
    V = _np_array(basis.V if hasattr(basis, "V") else basis)
    if V.ndim != 2 or V.shape[0] != X.shape[0]:
        raise ValueError(f"basis must have {X.shape[0]} rows, got shape {V.shape}")
    w, Mm = _inner_weights(basis, weights, M)
    if w is not None and (w.shape != (X.shape[0],) or np.any(w <= 0)):
        raise ValueError("weights must be a positive (n_rows,) array")

    def apply_W(Y):
        if Mm is not None:
            return Mm @ Y
        if w is not None:
            return w[:, None] * Y
        return Y

    def sqnorm_cols(Y, idx=None):
        Z = Y if idx is None else Y[idx]
        if Mm is not None:
            WZ = Mm @ Y if idx is None else Mm[np.ix_(idx, idx)] @ Z     # row error: diagonal block of M
            return np.maximum(np.sum(Z * WZ, axis=0), 0.0)
        if w is not None:
            ww = w if idx is None else w[idx]
            return np.sum(ww[:, None] * Z ** 2, axis=0)
        return np.sum(Z ** 2, axis=0)

    sizes = list(range(1, V.shape[1] + 1)) if sizes is None else [int(n) for n in sizes]
    if any(n < 1 or n > V.shape[1] for n in sizes):
        raise ValueError(f"sizes must lie in 1..{V.shape[1]}")
    WX = apply_W(X)
    out = dict(sizes=sizes, max=[], mean=[], per_snapshot=np.zeros((len(sizes), X.shape[1])),
               by_rows={k: [] for k in (rows or {})})
    xn = np.sqrt(sqnorm_cols(X))
    for k, n in enumerate(sizes):
        Vn = V[:, :n]
        G = Vn.T @ apply_W(Vn)
        C = np.linalg.solve(G, Vn.T @ WX)
        E = X - Vn @ C
        en = np.sqrt(sqnorm_cols(E))
        e = np.where(xn > 0, en / np.where(xn > 0, xn, 1.0), 0.0)
        out["per_snapshot"][k] = e
        out["max"].append(float(np.max(e)))
        out["mean"].append(float(np.mean(e)))
        for name, idx in (rows or {}).items():
            idx = np.asarray(idx)
            xr = np.sqrt(sqnorm_cols(X, idx))
            er = np.sqrt(sqnorm_cols(E, idx))
            out["by_rows"][name].append(float(np.max(np.where(xr > 0, er / np.where(xr > 0, xr, 1.0), 0.0))))
    return out


def time_integrated_error(y_rom, y_ref, t=None):
    """Relative time-integrated error  int ||y_rom(t) - y_ref(t)|| dt / int ||y_ref(t)|| dt  (Oliver et al. 2017,
    Eq. 71), with the trapezoidal rule. Axis 0 is time; the norm at each instant is the 2-norm over the remaining axes.
    `t` (length T) may be non-uniform; default uniform spacing. Returns the absolute integral if the reference is
    identically zero."""
    a = _np_array(y_rom)
    b = _np_array(y_ref)
    if a.shape != b.shape:
        raise ValueError(f"histories must have the same shape, got {a.shape} and {b.shape}")
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    T = a.shape[0]
    if T < 2:
        raise ValueError("need at least two time samples")
    tt = np.arange(T, dtype=float) if t is None else _np_array(t).ravel()
    if tt.shape != (T,) or np.any(np.diff(tt) <= 0):
        raise ValueError("t must be strictly increasing with one entry per time sample")
    de = np.linalg.norm((a - b).reshape(T, -1), axis=1)
    dr = np.linalg.norm(b.reshape(T, -1), axis=1)
    trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(tt)))
    num, den = trap(de), trap(dr)
    return num / den if den > 0 else num


def hyper_reduction_curve(G, b, tolerances, solver=None):
    """Selected integration points (elements) and training residual ||G w - b|| / ||b|| for each tolerance: the
    a-priori integration error on the training set, the hyper-reduction counterpart of `apriori_projection_error`.

    G, b : training matrix and target, as built by `hyper_reduction.ecsw_training_matrix` (or a cubature equivalent).
    tolerances : iterable of tolerances (any order; returned in the given order).
    solver : callable(G, b, tol) -> (w, info), default `hyper_reduction.ecsw_weights`. Any point-selection method with
        this signature can be compared on the same G, b.

    Returns dict(tolerances, n_points, residual, weights).
    """
    from .hyper_reduction import ecsw_weights
    solver = ecsw_weights if solver is None else solver
    G = _np_array(G)
    b = _np_array(b).ravel()
    bn = np.linalg.norm(b)
    out = dict(tolerances=[float(t) for t in tolerances], n_points=[], residual=[], weights=[])
    for tol in out["tolerances"]:
        w, _ = solver(G, b, tol=tol)
        w = _np_array(w).ravel()
        out["n_points"].append(int(np.count_nonzero(w)))
        out["residual"].append(float(np.linalg.norm(G @ w - b) / bn) if bn > 0 else float(np.linalg.norm(G @ w)))
        out["weights"].append(w)
    return out


def plateau_size(study, use="max", rel_band=0.1, min_in_band=2):
    """Smallest tested size from which the error stays within (1 + rel_band) times the smallest tested error: the
    "Optimal Quadrature Number" of Oliver et al. (2017, Section 5.2) when the sizes are integration-point counts, or the
    point where more modes stop helping when they are mode counts.

    study : dict with `sizes` and `use` lists (the output of `convergence_study`), sizes increasing.
    Returns dict(size, error, confirmed): `confirmed` is True when at least `min_in_band` tested sizes lie in the band
    from that size on, i.e. the plateau is seen and not just the last point. Based on tested sizes only; noisy errors
    at small sizes (as the paper reports) can make the answer depend on the tested grid.
    """
    sizes = list(study["sizes"])
    errs = np.asarray(study[use], dtype=float)
    if len(sizes) == 0 or len(errs) != len(sizes):
        raise ValueError("study needs equal-length, non-empty 'sizes' and error lists")
    if np.any(np.diff(sizes) <= 0):
        raise ValueError("study sizes must be increasing")
    band = (1.0 + rel_band) * float(np.min(errs))
    k = len(errs) - 1
    for j in range(len(errs)):
        if np.all(errs[j:] <= band):
            k = j
            break
    return dict(size=sizes[k], error=float(errs[k]), confirmed=bool(len(errs) - k >= min_in_band))


def design_abacus(mode_study, point_studies, tol, use="max", rel_band=0.1):
    """A-priori design of a hyper-reduced model from offline studies (Oliver et al. 2017, Section 5.3): the
    admissible error gives the number of modes, which in turn gives the number of integration points and the expected
    speed-up.

    mode_study : `convergence_study` over mode counts (reduced model without hyper-reduction, or with many points).
    point_studies : dict n_modes -> `convergence_study` over point counts at that mode count (run with timing=True for
        the speed-up).
    tol : admissible error (same norm and `use` statistic as the studies).

    Returns dict(n_modes, point_study_modes, n_points, error, speedup, plateau): `n_modes` is the smallest tested mode
    count meeting `tol` (None if none does); `point_study_modes` the smallest studied mode count >= n_modes; `n_points`
    the smallest tested point count of that study meeting `tol` (None if none does); `plateau` the result of
    `plateau_size` on that study. Nothing is extrapolated beyond the tested grids.
    """
    out = dict(n_modes=select_basis_size(mode_study, tol, use), point_study_modes=None, n_points=None, error=None,
               speedup=None, plateau=None)
    if out["n_modes"] is None:
        return out
    keys = sorted(k for k in point_studies if k >= out["n_modes"])
    if not keys:
        return out
    st = point_studies[keys[0]]
    out["point_study_modes"] = keys[0]
    out["plateau"] = plateau_size(st, use=use, rel_band=rel_band)
    for j, (n, e) in enumerate(zip(st["sizes"], st[use])):
        if e <= tol:
            out["n_points"], out["error"] = n, float(e)
            if "speedup" in st:
                out["speedup"] = float(st["speedup"][j])
            break
    return out
