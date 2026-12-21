# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Dynamic phase-field fracture with explicit central-difference time
integration and an energy ledger (item 233).

Per step the displacement is advanced by the explicit scheme with a lumped
(row-sum) mass matrix, then the damage field is updated by the (linear, bound
constrained) damage equation with the history field of the new strains, i.e. a
one-pass staggered scheme (the damage field lags the displacement by one step;
the step is limited by the CFL condition only).  Prescribed-velocity boundaries
are supported; the external work is the boundary force times the boundary
displacement increment, with the boundary force recovered from the equation of
motion.

Energy ledger (per recorded time)::

    kinetic + elastic + fracture - external_work  ~  0

where ``fracture`` is the phase-field crack energy (irreversible, so it is the
dissipated energy).  ``balance`` is the residual divided by the external work.

Consistent unit systems are the user's responsibility; the Kalthoff-Winkler
builder uses mm, N, tonne, s (E in MPa, density in t/mm^3, velocity in mm/s).

References (methods in this module are adopted from)
----------------------------------------------------
- Borden, Verhoosel, Scott, Hughes & Landis (2012) CMAME 217-220:77 (dynamic
  phase-field fracture, Kalthoff-Winkler).
- Hofacker & Miehe (2012) IJNME 93:276.
- Kalthoff & Winkler (1988) in Impact Loading and Dynamic Behavior of
  Materials (experiment, failure-mode transition; crack angle ~ 70 deg).
- Belytschko & Hughes (1983) Computational Methods for Transient Analysis
  (central differences, lumped mass, CFL).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .phase_field import PhaseFieldFE

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["lumped_mass", "stable_dt", "solve_dynamic_explicit",
           "kalthoff_winkler", "kw_crack_angles"]


def lumped_mass(model, rho):
    """Row-sum lumped mass per dof (length ``2 nn``)."""
    me = rho * np.einsum("qi,eq->ei", model.Nq, model.detw)
    m = np.bincount(model.elems.ravel(), me.ravel(), model.nn)
    return np.repeat(m, 2)


def stable_dt(model, rho, safety=0.9, iters=80, seed=0):
    """CFL step ``safety * 2 / omega_max`` from power iteration on ``M^-1 K``
    (undamaged stiffness, which bounds the damaged one)."""
    M = lumped_mass(model, rho)
    _, K = model.assemble_u(np.zeros(2 * model.nn), np.zeros(model.nn))
    x = np.random.default_rng(seed).standard_normal(2 * model.nn)
    lam = 0.0
    for _ in range(iters):
        y = (K @ x) / M
        lam = np.linalg.norm(y) / np.linalg.norm(x)
        x = y / np.linalg.norm(y)
    return safety * 2.0 / np.sqrt(lam * 1.02)      # 2 % margin on the power-iteration estimate


def _fast_damage(model, Hgp, lb):
    """Unconstrained SPD solve (AT2, history field) with clipping to [lb, 1]."""
    A, b = model.damage_system(Hgp)
    d = spsolve(A.tocsc(), b)
    return np.clip(d, lb, 1.0)


def solve_dynamic_explicit(model, rho, dt, n_steps, bc_dofs, bc_velocity,
                           damage_every=1, record_every=1, callback=None):
    """Explicit dynamic phase-field run from rest.

    ``bc_dofs``: prescribed-velocity dofs; ``bc_velocity(t)`` returns their
    velocities (array or scalar) at time ``t``.  The damage field is updated
    every ``damage_every`` steps (history field is always updated).
    Returns a dict with ``t, kinetic, elastic, fracture, external, balance``
    (recorded every ``record_every`` steps), the final ``U, V, d``, the
    ``dt`` and the number of steps actually run.  Mutates ``model`` (U, d, H).
    """
    if model.model not in ("AT1", "AT2"):
        raise NotImplementedError("dynamic driver supports AT1 and AT2")
    nn = model.nn
    M = lumped_mass(model, rho)
    bc = np.asarray(bc_dofs, int)
    free = model._free(bc)
    U = model.U.copy(); d = model.d.copy()
    V = np.zeros(2 * nn)                       # v_{n-1/2}
    H = model.H.copy()
    d_prev = d.copy()
    W_ext = 0.0
    rec = {k: [] for k in ("t", "kinetic", "elastic", "fracture", "external", "balance")}
    fast = model.model == "AT2" and model.irrev == "history"

    def _record(n, Vn):
        ke = 0.5 * float(np.sum(M * Vn ** 2))
        el, fr = model.elastic_energy(U, d), model.fracture_energy(d)
        rec["t"].append(n * dt); rec["kinetic"].append(ke); rec["elastic"].append(el)
        rec["fracture"].append(fr); rec["external"].append(W_ext)
        rec["balance"].append((ke + el + fr - W_ext) / max(abs(W_ext), 1e-300))

    _record(0, np.zeros(2 * nn))
    for n in range(n_steps):
        t_half = (n + 0.5) * dt
        f = model.assemble_u(U, d, want_K=False)
        a = np.zeros(2 * nn)
        a[free] = -f[free] / M[free]
        Vnew = V + dt * a
        vb = np.broadcast_to(np.asarray(bc_velocity(t_half), float), bc.shape)
        Vnew[bc] = vb
        # boundary force from the equation of motion (a_p from the prescribed motion)
        a_bc = (Vnew[bc] - V[bc]) / dt
        F_bc = M[bc] * a_bc + f[bc]
        Unew = U + dt * Vnew
        W_ext += float(F_bc @ (Unew[bc] - U[bc]))
        U = Unew
        psi = model.psi_plus(U)
        H = np.maximum(H, psi)
        if (n + 1) % damage_every == 0:
            lb = d_prev if model.irrev == "bound" else np.zeros(nn)
            if fast:
                d = _fast_damage(model, H, lb)
            else:
                Hg = H if model.irrev == "history" else psi
                d, _ = model.solve_damage(Hg, lb=lb, d0=d)
            d = np.maximum(d, d_prev) if model.irrev == "bound" else d
            d_prev = d.copy()
        if (n + 1) % record_every == 0:
            _record(n + 1, 0.5 * (V + Vnew))
        V = Vnew
        if callback is not None:
            callback(n + 1, (n + 1) * dt, U, d)
    model.U, model.d, model.H, model.d_prev = U, d, H, d_prev
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(U=U, V=V, d=d, dt=dt, n_steps=n_steps)
    return out


# --------------------------------------------------------------------------
# Kalthoff-Winkler
# --------------------------------------------------------------------------
def _slit_grid(xs, ys, slits):
    """Structured Quad4 grid with several horizontal slits.  ``slits`` is a list
    of ``(j, i_end)``: a slit on grid line ``j`` from the left edge (index 0) to
    node index ``i_end`` (the tip node is shared, nodes before it duplicated; the
    upper face keeps the original ids, the lower face gets new ids)."""
    nx, ny = len(xs) - 1, len(ys) - 1
    nid = lambda i, j: i * (ny + 1) + j
    nodes = [[xs[i], ys[j]] for i in range(nx + 1) for j in range(ny + 1)]
    dup = {}
    for j, ie in slits:
        for i in range(0, ie):
            dup[nid(i, j)] = len(nodes)
            nodes.append([xs[i], ys[j]])
    lines = {j for j, _ in slits}
    el = []
    for i in range(nx):
        for j in range(ny):
            q = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            if (j + 1) in lines:
                q[2] = dup.get(q[2], q[2]); q[3] = dup.get(q[3], q[3])
            el.append(q)
    return np.array(nodes), np.array(el, dtype=int)


def kalthoff_winkler(h=1.0, ell=None, E=190e3, nu=0.3, rho=8e-9, Gc=22.2, v0=16.5e3,
                     t_ramp=1e-6, model="AT2", split="spectral", separation=9.0,
                     width=100.0, notch=50.0):
    """Kalthoff-Winkler plate (100 x 100 mm, two 50 mm notches ``separation`` apart,
    projectile velocity ``v0`` on the edge between the notches), in mm, N,
    tonne, s.  Plane strain Quad4 grid with spacing about ``h`` (the notch lines are
    grid lines).  ``ell`` defaults to 1.5 h.

    Returns ``(model, bc_dofs, bc_velocity(t), info)``; ``info`` holds the notch
    tip coordinates and the recommended end time (80 microseconds)."""
    ell = 1.5 * h if ell is None else ell
    yc = 0.5 * width
    y1, y2 = yc - 0.5 * separation, yc + 0.5 * separation
    nlow = max(int(round(y1 / h)), 2)
    nmid = max(int(round(separation / h)), 2)
    nhigh = max(int(round((width - y2) / h)), 2)
    ys = np.r_[np.linspace(0, y1, nlow + 1), np.linspace(y1, y2, nmid + 1)[1:],
               np.linspace(y2, width, nhigh + 1)[1:]]
    nx = int(round(width / h))
    xs = np.linspace(0, width, nx + 1)
    ie = int(round(notch / (width / nx)))
    j1, j2 = nlow, nlow + nmid
    nodes, el = _slit_grid(xs, ys, [(j1, ie), (j2, ie)])
    m = PhaseFieldFE(nodes, el, E, nu, Gc, ell, model=model, split=split,
                     irreversibility="history", k=1e-9)
    cen = nodes[el].mean(axis=1)
    inblock = (cen[:, 1] > y1) & (cen[:, 1] < y2) & (cen[:, 0] < xs[1] + 1e-9)
    bn = np.unique(el[inblock])
    bn = bn[nodes[bn, 0] < 1e-9]                 # left-edge nodes of the impacted block
    bc = 2 * bn                                  # u_x of the impacted nodes

    def vel(t):
        return v0 * min(1.0, t / t_ramp)
    info = {"tips": ((xs[ie], y1), (xs[ie], y2)), "t_end": 80e-6, "ell": ell,
            "n_elements": len(el), "h": h, "v0": v0}
    return m, bc, vel, info


def kw_crack_angles(model, info, threshold=0.9):
    """Crack angles (deg from +x) of the upper and lower branches measured from
    the notch tips to the farthest damaged node (d > threshold) that lies on the
    far side of the respective notch line and ahead of the tip."""
    out = []
    for tip, sgn in ((info["tips"][1], 1.0), (info["tips"][0], -1.0)):
        idx = np.flatnonzero(model.d > threshold)
        p = model.nodes[idx]
        sel = (p[:, 0] > tip[0] + 2 * info["ell"]) & (sgn * (p[:, 1] - tip[1]) > 2 * info["ell"])
        if not sel.any():
            out.append(float("nan")); continue
        p = p[sel]
        far = p[np.argmax(np.linalg.norm(p - np.array(tip), axis=1))]
        v = far - np.array(tip)
        out.append(float(np.degrees(np.arctan2(v[1], v[0]))))
    return tuple(out)
