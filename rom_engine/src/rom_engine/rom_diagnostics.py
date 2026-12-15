# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
rom_diagnostics.py -- splits the error of a surrogate-force nonlinear ROM into a representability part, a Galerkin
dynamics part and a force-approximation part, so that a failing ROM can be traced to its basis or to its force model.

THE DECOMPOSITION. Let `u_FE(t)` be a full-order trajectory, `V` the reduced basis, and run two reduced models from the
SAME reduced initial state with the SAME integrator, step and tolerances:

    u_G = V q_G   Galerkin ROM with the exactly projected force  f_r(q) = V^T f_int(V q)   (`IntrusiveNonlinearROM`)
    u_S = V q_S   surrogate ROM with a reduced force model          f_r(q) = K_r q + F_nl(q) (`SurrogateForceROM`)

and let `q_FE = M_r^-1 V^T M u_FE` be the mass-weighted projection of the reference, `u_P = V q_FE`. Then exactly

    u_FE - u_S = (u_FE - u_P)        representability: what no trajectory in span(V) can reproduce
               + (u_P  - u_G)        Galerkin dynamics: error of the exact-force reduced dynamics inside span(V)
               + (u_G  - u_S)        force approximation: what the fitted force adds on top of exact projection

The identity is a telescoping sum, so it holds for any norm and for any output functional applied to the four
trajectories (`output_fn`). The separate norms need not add up. Two exact relations do hold in the mass norm:
`u_FE - u_P` is M-orthogonal to span(V), so  ||u_FE - u_S||_M^2 = ||u_FE - u_P||_M^2 + ||V (q_FE - q_S)||_M^2  at every
instant (reported as `in_span`). The split of the in-span part into dynamics and force is path dependent (it measures
the force error along the exact-force trajectory); it is not an orthogonal decomposition.

WHAT IT IS FOR. If the force component is small against the other two, improving the force model cannot help and the
basis must change; if the representability component dominates, no reduced dynamics on this basis can help. This is the
diagnostic used in the beam study recorded in the run sheet (exact versus cubic force on 9- and 10-coordinate bases).

REQUIREMENTS. The surrogate must map the reduced coordinates q of THIS basis to a reduced force in the same coordinates
(for `PolynomialModalROM`, `ICEROM` etc. fitted on this basis, that holds when V is the basis the model was trained on;
these models are usually trained with a mass-normalised V, for which M_r = I). The reference must be sampled at
t_k = k dt, k = 0..n_steps. The Galerkin ROM evaluates the full-order internal force at every stage: the cost of one
diagnostic run is that of the exact-force ROM, not of the surrogate.

Not provided: torch integration of the surrogate ROM (the torch methods of `IntrusiveNonlinearROM` would fall back to
the full-order force, so `SurrogateForceROM` refuses them).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import lu_solve

from .intrusive_nonlinear_rom import IntrusiveNonlinearROM

_COMPONENTS = ("representability", "dynamics", "force", "total", "in_span")


class SurrogateForceROM(IntrusiveNonlinearROM):
    """An `IntrusiveNonlinearROM` whose restoring force comes from a reduced force model instead of the full-order
    model. It shares the reduced matrices `M_r`, `D_r`, `K_r`, the load projection and all three NumPy integrators of the
    Galerkin ROM it is built from, so the two models differ ONLY in the restoring force.

    Parameters
    ----------
    galerkin_rom : IntrusiveNonlinearROM
        The exact-force ROM on the same basis (its matrices are reused; no further full-order tangent call is made).
    force_model : object
        Reduced force model. Called as `force_model.force(q)` if it has that method, otherwise `force_model.predict(q)`.
        Its Jacobian `force_model.jacobian(q)` is used by `integrate_newton_newmark`; without one, a central finite
        difference is used.
    model_returns : {"nonlinear", "total"}
        "nonlinear" (default, the convention of `PolynomialModalROM`): the model returns F_nl(q) and the restoring force
        is K_r q + F_nl(q). "total": the model returns the whole reduced restoring force.
    fd_step : float
        Relative step of the finite-difference Jacobian (only used when the model has no `jacobian`).
    """

    def __init__(self, galerkin_rom, force_model, model_returns="nonlinear", fd_step=1e-6):
        if not isinstance(galerkin_rom, IntrusiveNonlinearROM):
            raise TypeError("galerkin_rom must be an IntrusiveNonlinearROM")
        if model_returns not in ("nonlinear", "total"):
            raise ValueError("model_returns must be 'nonlinear' or 'total'")
        self.__dict__.update(galerkin_rom.__dict__)
        self.force_model = force_model
        self.model_returns = model_returns
        self.fd_step = float(fd_step)
        self._eval = force_model.force if hasattr(force_model, "force") else force_model.predict

    def _model(self, q):
        return np.asarray(self._eval(np.asarray(q, float)), float)

    def reduced_internal_force(self, q):
        q = np.asarray(q, float)
        f = self._model(q)
        return self.K_r @ q + f if self.model_returns == "nonlinear" else f

    def f_nl(self, q):
        q = np.asarray(q, float)
        f = self._model(q)
        return f if self.model_returns == "nonlinear" else f - self.K_r @ q

    def _model_jacobian(self, q):
        if hasattr(self.force_model, "jacobian"):
            try:
                return np.asarray(self.force_model.jacobian(q), float)
            except NotImplementedError:
                pass
        n = q.size
        J = np.zeros((n, n))
        h = self.fd_step * max(1.0, float(np.max(np.abs(q))))
        for j in range(n):
            e = np.zeros(n)
            e[j] = h
            J[:, j] = (self._model(q + e) - self._model(q - e)) / (2.0 * h)
        return J

    def reduced_tangent(self, q):
        q = np.asarray(q, float)
        J = self._model_jacobian(q)
        return self.K_r + J if self.model_returns == "nonlinear" else J

    def _no_torch(self, *args, **kwargs):
        raise NotImplementedError("SurrogateForceROM supports the NumPy integrators only")

    integrate_rk4_torch = _no_torch
    integrate_newton_newmark_torch = _no_torch


@dataclass
class ErrorDecomposition:
    """Result of `decompose_rom_error`.

    Attributes
    ----------
    t : (T,) times.
    q_fe, q_g, q_s : (T, r) projected reference, Galerkin and surrogate reduced histories.
    relative_rms : dict component -> relative RMS over time, sqrt(sum_k ||e(t_k)||^2 / sum_k ||u_FE(t_k)||^2), in the
        chosen norm. Components: "representability" (u_FE - u_P), "dynamics" (u_P - u_G), "force" (u_G - u_S),
        "total" (u_FE - u_S), "in_span" (u_P - u_S = V (q_FE - q_S)).
    relative_max : dict component -> max_k ||e(t_k)|| / max_k ||u_FE(t_k)||.
    modal_rms : dict {"dynamics", "force", "total"} -> (r,) array, RMS over time of the coordinate error
        (q_FE - q_G, q_G - q_S, q_FE - q_S) divided by max_t |q_FE,i| (the normalised modal error of the validation note).
    identity_residual : max over time and DOFs of |(u_FE - u_S) - sum of the three components| (round-off check).
    pythagoras_residual : (mass norm only, else None) max_k | ||total||^2 - ||repr||^2 - ||in_span||^2 | / max_k ||u_FE||^2.
    outputs : None, or dict with the same keys as `relative_rms` holding the relative RMS of the output components, and
        "histories": dict {"fe", "projected", "galerkin", "surrogate"} -> (T, n_out) output histories.
    norm : "mass" or "euclidean".
    """
    t: np.ndarray
    q_fe: np.ndarray
    q_g: np.ndarray
    q_s: np.ndarray
    relative_rms: dict
    relative_max: dict
    modal_rms: dict
    identity_residual: float
    pythagoras_residual: object
    outputs: object = None
    norm: str = "mass"
    _V: np.ndarray = field(default=None, repr=False)

    def component_history(self, component, u_fe):
        """Reconstruct one component history (T, n_dof) from the stored reduced histories and the reference."""
        V = self._V
        u_p = self.q_fe @ V.T
        if component == "representability":
            return np.asarray(u_fe) - u_p
        if component == "dynamics":
            return u_p - self.q_g @ V.T
        if component == "force":
            return (self.q_g - self.q_s) @ V.T
        if component == "total":
            return np.asarray(u_fe) - self.q_s @ V.T
        if component == "in_span":
            return (self.q_fe - self.q_s) @ V.T
        raise ValueError(f"unknown component {component!r}; expected one of {_COMPONENTS}")

    def summary(self):
        """One-line-per-component text summary."""
        lines = [f"error decomposition ({self.norm} norm), relative RMS / relative max:"]
        for c in _COMPONENTS:
            lines.append(f"  {c:17s} {self.relative_rms[c]:.4e} / {self.relative_max[c]:.4e}")
        lines.append(f"  identity residual {self.identity_residual:.2e}")
        return "\n".join(lines)


def _integrate(rom, q0, qdot0, dt, n_steps, integrator, kwargs):
    if integrator == "newton_newmark":
        t, q, _ = rom.integrate_newton_newmark(q0, qdot0, dt, n_steps, **kwargs)
    elif integrator == "rk4":
        t, q, _ = rom.integrate_rk4(q0, qdot0, dt, n_steps)
    elif integrator == "solve_ivp":
        t_eval = np.arange(n_steps + 1) * dt
        t, q, _, sol = rom.integrate_solve_ivp(q0, qdot0, (0.0, t_eval[-1]), t_eval=t_eval, **kwargs)
        if not sol.success or q.shape[0] != n_steps + 1:
            raise RuntimeError(f"solve_ivp failed: {sol.message}")
    else:
        raise ValueError("integrator must be 'newton_newmark', 'rk4' or 'solve_ivp'")
    if not np.all(np.isfinite(q)):
        raise FloatingPointError(f"{type(rom).__name__} produced non-finite states")
    return t, q


def decompose_rom_error(galerkin_rom, surrogate_rom, u_fe, dt, u0=None, v0=None, q0=None, qdot0=None,
                        integrator="newton_newmark", integrator_kwargs=None, norm="mass", output_fn=None):
    """Split the error of a surrogate-force ROM against a full-order trajectory into representability, Galerkin
    dynamics and force-approximation components (see module docstring).

    Parameters
    ----------
    galerkin_rom : IntrusiveNonlinearROM
        Exact projected-force ROM on the basis V.
    surrogate_rom : SurrogateForceROM, or a reduced force model
        If a force model is passed, it is wrapped as `SurrogateForceROM(galerkin_rom, model)`.
    u_fe : (T, n_dof) array
        Full-order reference at t_k = k dt, k = 0..T-1, in the DOF ordering of V.
    dt : float
        Time step of the reference and of both reduced integrations.
    u0, v0 : (n_dof,) arrays, optional
        Full-order initial state; projected by `galerkin_rom.initial_conditions` (mass-weighted). Default: u0 = u_fe[0],
        v0 = 0.
    q0, qdot0 : (r,) arrays, optional
        Reduced initial state; overrides u0 / v0 when given.
    integrator : {"newton_newmark", "rk4", "solve_ivp"}
        Used for BOTH reduced models.
    integrator_kwargs : dict, optional
        Forwarded to `integrate_newton_newmark` or `integrate_solve_ivp`.
    norm : {"mass", "euclidean"}
        Spatial norm of the components.
    output_fn : callable, optional
        Maps a (T, n_dof) displacement history to a (T, n_out) output history (for example surface strain). The same
        telescoping identity applies to outputs, linear or not.

    Returns
    -------
    ErrorDecomposition
    """
    if not isinstance(galerkin_rom, IntrusiveNonlinearROM):
        raise TypeError("galerkin_rom must be an IntrusiveNonlinearROM")
    if not isinstance(surrogate_rom, IntrusiveNonlinearROM):
        surrogate_rom = SurrogateForceROM(galerkin_rom, surrogate_rom)
    if surrogate_rom.V.shape != galerkin_rom.V.shape or not np.array_equal(surrogate_rom.V, galerkin_rom.V):
        raise ValueError("the two ROMs must use the same basis V")
    if norm not in ("mass", "euclidean"):
        raise ValueError("norm must be 'mass' or 'euclidean'")

    V = galerkin_rom.V
    M = galerkin_rom.M
    u_fe = np.asarray(u_fe, float)
    if u_fe.ndim != 2 or u_fe.shape[1] != V.shape[0]:
        raise ValueError(f"u_fe must have shape (T, {V.shape[0]}), got {u_fe.shape}")
    n_steps = u_fe.shape[0] - 1
    kwargs = dict(integrator_kwargs or {})

    if q0 is None:
        u0 = u_fe[0] if u0 is None else np.asarray(u0, float)
        q0, _ = galerkin_rom.initial_conditions(u0_full=u0)
    if qdot0 is None:
        if v0 is None:
            qdot0 = np.zeros(V.shape[1])
        else:
            _, qdot0 = galerkin_rom.initial_conditions(v0_full=v0)
    q0 = np.asarray(q0, float)
    qdot0 = np.asarray(qdot0, float)

    t, q_g = _integrate(galerkin_rom, q0, qdot0, dt, n_steps, integrator, kwargs)
    _, q_s = _integrate(surrogate_rom, q0, qdot0, dt, n_steps, integrator, kwargs)

    # Mass-weighted projection of the reference: q_FE = M_r^-1 V^T M u_FE (batched over time).
    MU = (M @ u_fe.T)
    q_fe = lu_solve(galerkin_rom._M_r_lu, V.T @ MU).T

    u_p = q_fe @ V.T
    u_g = q_g @ V.T
    u_s = q_s @ V.T
    comps = {
        "representability": u_fe - u_p,
        "dynamics": u_p - u_g,
        "force": u_g - u_s,
        "total": u_fe - u_s,
        "in_span": u_p - u_s,
    }
    identity_residual = float(np.max(np.abs(comps["total"] - comps["representability"]
                                            - comps["dynamics"] - comps["force"])))

    if norm == "mass":
        def sq(E):
            return np.einsum("ti,ti->t", E, (M @ E.T).T)
    else:
        def sq(E):
            return np.einsum("ti,ti->t", E, E)

    ref_sq = sq(u_fe)
    ref_sum = float(np.sum(ref_sq))
    ref_max = float(np.sqrt(np.max(ref_sq)))
    if ref_sum <= 0.0:
        raise ValueError("the reference trajectory is identically zero; relative errors are undefined")
    comp_sq = {c: sq(E) for c, E in comps.items()}
    relative_rms = {c: float(np.sqrt(np.sum(s) / ref_sum)) for c, s in comp_sq.items()}
    relative_max = {c: float(np.sqrt(np.max(s)) / ref_max) for c, s in comp_sq.items()}

    pythagoras = None
    if norm == "mass":
        pythagoras = float(np.max(np.abs(comp_sq["total"] - comp_sq["representability"] - comp_sq["in_span"]))
                           / np.max(ref_sq))

    scale = np.max(np.abs(q_fe), axis=0)
    scale = np.where(scale > 0, scale, 1.0)

    def mrms(dq):
        return np.sqrt(np.mean(dq ** 2, axis=0)) / scale

    modal_rms = {"dynamics": mrms(q_fe - q_g), "force": mrms(q_g - q_s), "total": mrms(q_fe - q_s)}

    outputs = None
    if output_fn is not None:
        y = {"fe": np.asarray(output_fn(u_fe), float), "projected": np.asarray(output_fn(u_p), float),
             "galerkin": np.asarray(output_fn(u_g), float), "surrogate": np.asarray(output_fn(u_s), float)}
        y = {k: (v[:, None] if v.ndim == 1 else v) for k, v in y.items()}
        yc = {"representability": y["fe"] - y["projected"], "dynamics": y["projected"] - y["galerkin"],
              "force": y["galerkin"] - y["surrogate"], "total": y["fe"] - y["surrogate"],
              "in_span": y["projected"] - y["surrogate"]}
        yref = float(np.sum(y["fe"] ** 2))
        outputs = {c: (float(np.sqrt(np.sum(E ** 2) / yref)) if yref > 0 else float("nan")) for c, E in yc.items()}
        outputs["histories"] = y

    return ErrorDecomposition(t=t, q_fe=q_fe, q_g=q_g, q_s=q_s, relative_rms=relative_rms,
                              relative_max=relative_max, modal_rms=modal_rms, identity_residual=identity_residual,
                              pythagoras_residual=pythagoras, outputs=outputs, norm=norm, _V=V)
