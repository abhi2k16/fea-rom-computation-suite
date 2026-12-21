# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
subcycling.py -- mixed-time (subcycled) explicit integration, nodal partition (item 153).

``solve_transient_explicit_subcycled`` advances a set of FAST nodes (a refined region, a stiff interface layer) with
a step ``dt / m`` and all other (SLOW) nodes with the step ``dt``, synchronised every ``dt``. Per slow step:

  1. the full internal force is evaluated at the synchronisation time and the slow nodes are advanced
     (leapfrog: v(n+1/2) = v(n-1/2) + dt a(n), u(n+1) = u(n) + dt v(n+1/2));
  2. the fast nodes are advanced in ``m`` substeps of ``dt / m``; at each substep only the FAST ELEMENTS (elements
     with at least one fast node) are evaluated, with the slow nodes' displacements interpolated linearly in time
     between u(n) and u(n+1). The force that fast elements exert on slow nodes is therefore taken at the
     synchronisation time only (a constant-force approximation over the slow step).

The state of path-dependent elements (the cohesive layer) is committed after every substep for the fast elements and
at synchronisation for the slow elements, so a fast cohesive layer sees its own time step. The result is returned at
the synchronisation times; ``info`` reports the number of element evaluations against the all-fast single-step run.

Limits: two step levels (fast = dt/m, slow = dt); lumped mass, no damping, no contact elements / springs; stable only
if dt is below the slow-region limit and dt/m below the fast-region limit. Mixed-time schemes of this family are known
to lose stability for narrow step ratios without numerical damping, so the stability test of this item measures the
energy drift on a linear wave problem instead of assuming it.

References (methods in this module are adopted from):
  - T. Belytschko, R. Mullen (1978), "Stability of explicit-implicit mesh partitions in time integration", Int. J.
    Numer. Methods Eng. 12:1575-1586
  - T. Belytschko, H. J. Yen, R. Mullen (1979), "Mixed methods for time integration", Comput. Methods Appl. Mech.
    Eng. 17/18:259-275
  - W. J. T. Daniel (1997), "A study of the stability of subcycling algorithms in structural dynamics", Comput.
    Methods Appl. Mech. Eng. 156:1-13
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

__all__ = ["element_masks", "force_subset", "commit_subset", "solve_transient_explicit_subcycled"]


def element_masks(fes, fast_nodes):
    """``{block: bool array}``: True for the elements that touch at least one node of ``fast_nodes``."""
    fast = set(int(n) for n in np.asarray(fast_nodes).ravel())
    return {name: np.array([any(int(n) in fast for n in conn) for conn in connectivity], bool)
            for name, _, connectivity in fes._blocks}


def force_subset(fes, u, mat, masks, **kwargs):
    """Internal force of the elements selected by ``masks`` only (per-element loop, committed states passed)."""
    F = np.zeros(fes.n_dof)
    for name, formulation, connectivity in fes._blocks:
        sel = masks.get(name)
        if sel is None or not sel.any():
            continue
        block_mat = fes._per_block_arg(mat, name)
        states = fes.state[name] if fes.state is not None else None
        for i in np.flatnonzero(sel):
            conn = connectivity[i]
            g = fes._global_dofs(conn)
            kw = dict(kwargs)
            if states is not None:
                kw["state"] = states[i]
            F[g] += formulation.internal_force(fes.mesh.nodes[conn], u[g], block_mat, **kw)
    return F


def commit_subset(fes, u, mat, masks, **kwargs):
    """Commit the path-dependent state of the selected elements at displacement ``u``."""
    if fes.state is None:
        return
    for name, formulation, connectivity in fes._blocks:
        sel = masks.get(name)
        if sel is None or not hasattr(formulation, "commit_state"):
            continue
        block_mat = fes._per_block_arg(mat, name)
        states = fes.state[name]
        for i in np.flatnonzero(sel):
            if states[i] is None:
                continue
            conn = connectivity[i]
            g = fes._global_dofs(conn)
            states[i] = formulation.commit_state(fes.mesh.nodes[conn], u[g], block_mat, states[i], **kwargs)


def solve_transient_explicit_subcycled(fesystem, mat, load, T_total, dt, m, fast_nodes, u0=None, v0=None, **kwargs):
    """Subcycled central-difference integration (see the module docstring). ``dt`` is the SLOW step, the fast nodes
    ``fast_nodes`` use ``dt / m`` (``m`` a positive integer). Returns ``(t, U_hist, info)`` with the histories at the
    synchronisation times and ``info = {"element_evaluations", "single_step_evaluations", "n_fast_elements",
    "n_elements", "fast_dt", "slow_dt"}``; ``single_step_evaluations`` is the count an all-fast run of the same
    duration would need."""
    if m < 1 or int(m) != m:
        raise ValueError("solve_transient_explicit_subcycled: m must be a positive integer")
    m = int(m)
    assert fesystem.M_lumped is not None, "call assemble_lumped_mass() first"
    if fesystem.C is not None:
        raise ValueError("solve_transient_explicit_subcycled: damping is not supported")
    if fesystem.contact_elements or fesystem.contact_sets or fesystem._extra_K:
        raise NotImplementedError("solve_transient_explicit_subcycled: contact elements, springs and foundations are not supported")
    n_dof, npn = fesystem.n_dof, fesystem.npn
    free = np.asarray(fesystem.free_dofs)
    is_fast_node = np.zeros(len(fesystem.mesh.nodes), bool)
    is_fast_node[np.asarray(fast_nodes, int)] = True
    fast_dof = np.repeat(is_fast_node, npn)[free]
    fdof, sdof = free[fast_dof], free[~fast_dof]
    if len(fdof) == 0 or len(sdof) == 0:
        raise ValueError("solve_transient_explicit_subcycled: both the fast and the slow node groups must contain free DOFs")
    masks = element_masks(fesystem, np.flatnonzero(is_fast_node))
    slow_only = {k: ~v for k, v in masks.items()}
    n_fast = int(sum(v.sum() for v in masks.values()))
    n_elem = int(sum(len(v) for v in masks.values()))
    mdiag = np.diag(fesystem.M_lumped)
    n_steps = int(round(T_total / dt))
    dtf = dt / m

    def Fext(t):
        return load.force_at(t, n_dof, npn)

    u = np.zeros(n_dof) if u0 is None else np.asarray(u0, float).copy()
    u[fesystem.fixed_dofs_array] = 0.0
    v0 = np.zeros(n_dof) if v0 is None else np.asarray(v0, float)
    F0 = Fext(0.0) - fesystem.assemble_internal_force(u, mat, **kwargs)
    a0 = np.zeros(n_dof)
    a0[free] = F0[free] / mdiag[free]
    v = np.zeros(n_dof)                                  # v(n-1/2): half a step back, per group
    v[sdof] = v0[sdof] - 0.5 * dt * a0[sdof]
    v[fdof] = v0[fdof] - 0.5 * dtf * a0[fdof]
    fesystem.commit_all_states(u, mat, **kwargs)
    U = np.zeros((n_steps + 1, n_dof))
    U[0] = u
    evals = 0
    for n in range(n_steps):
        tn = n * dt
        F = fesystem.assemble_internal_force(u, mat, **kwargs)
        evals += n_elem
        a = (Fext(tn) - F) / np.where(mdiag > 0, mdiag, 1.0)
        u_slow0 = u[sdof].copy()
        v[sdof] += dt * a[sdof]
        u_slow1 = u_slow0 + dt * v[sdof]
        # fast substeps (the first uses the full force already evaluated at tn)
        v[fdof] += dtf * a[fdof]
        u[fdof] += dtf * v[fdof]
        for j in range(1, m + 1):
            u[sdof] = u_slow0 + (j / m) * (u_slow1 - u_slow0)
            commit_subset(fesystem, u, mat, masks, **kwargs)
            if j == m:
                break
            Ff = force_subset(fesystem, u, mat, masks, **kwargs)
            evals += n_fast
            af = (Fext(tn + j * dtf)[fdof] - Ff[fdof]) / mdiag[fdof]
            v[fdof] += dtf * af
            u[fdof] += dtf * v[fdof]
        commit_subset(fesystem, u, mat, slow_only, **kwargs)
        U[n + 1] = u
    t = np.arange(n_steps + 1) * dt
    info = {"element_evaluations": evals, "single_step_evaluations": n_elem * m * n_steps,
            "n_fast_elements": n_fast, "n_elements": n_elem, "fast_dt": dtf, "slow_dt": dt}
    return t, U, info
