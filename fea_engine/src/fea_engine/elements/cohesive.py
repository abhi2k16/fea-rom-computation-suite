# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
cohesive.py -- zero-thickness 2-D cohesive interface element (item 149).

``Cohesive2D`` joins two edges of a plane mesh that start coincident: nodes 0, 1 lie on the "minus" face and nodes
2, 3 on the "plus" face, with node 2 paired with node 0 and node 3 with node 1 (same order along the interface).
The reference tangent runs from node 0 to node 1 and the normal is the tangent rotated by +90 degrees, so a positive
normal separation means the plus face moves away from the minus face when the plus face lies on the normal side.
The separation at a point is ``delta = R (u_plus - u_minus)`` in the local (tangential, normal) frame and the
traction comes from a pluggable law (``fea_engine.materials.cohesive_laws``).

Behaviour
  * ``mat`` is a ``CohesiveLaw`` instance; ``thickness`` multiplies the line integral (out-of-plane width).
  * Integration along the interface is ``"lobatto"`` (2 nodal points, the usual choice for stiff penalty
    interfaces, avoids traction oscillation) or ``"gauss"`` (2 Gauss points).
  * ``finite_rotation=False`` (default) fixes the local frame in the reference configuration (small rotations,
    exact consistent tangent). ``True`` rebuilds the frame from the current mid-surface; then the tangent is a
    central difference of the internal force.
  * State (per integration point: committed law state, ``{"pts": [...]}``) is advanced by ``commit_state`` only when
    a load step has converged, like every path-dependent element here. The law arrives through ``mat``, so the
    per-point law states are created lazily on first use.
  * Mass is zero; the interface contributes a stiffness ``penalty_stiffness`` per unit area, which the explicit
    drivers must include in the critical time step (``critical_stiffness``).

References (methods in this module are adopted from):
  - X.-P. Xu, A. Needleman (1994), J. Mech. Phys. Solids 42:1397-1434
  - P. P. Camanho, C. G. Davila (2002), NASA/TM-2002-211737
  - A. Turon, C. G. Davila, P. P. Camanho, J. Costa (2007), "An engineering solution for mesh size effects in the
    simulation of delamination using cohesive zone models", Eng. Fract. Mech. 74:1665-1682
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .base import Element


class Cohesive2D(Element):
    n_nodes, dofs_per_node, dim, gauss_order = 4, 2, 1, 2
    supports_batch = False

    def __init__(self, integration="lobatto", finite_rotation=False):
        if integration not in ("lobatto", "gauss"):
            raise ValueError("Cohesive2D: integration must be 'lobatto' or 'gauss'")
        self.integration = integration
        self.finite_rotation = bool(finite_rotation)

    # ---- geometry ---------------------------------------------------------------------------------------------
    def _points(self):
        if self.integration == "lobatto":
            return np.array([0.0, 1.0]), np.array([0.5, 0.5])
        g = 0.5 / np.sqrt(3.0)
        return np.array([0.5 - g, 0.5 + g]), np.array([0.5, 0.5])

    def _frame(self, elem_coords, u_elem):
        """Return (R, L): rotation to the local (t, n) frame and the interface length."""
        x = np.asarray(elem_coords, dtype=float)
        if self.finite_rotation:
            u = np.asarray(u_elem, dtype=float).reshape(4, 2)
            x = x + u
        mid0 = 0.5 * (x[0] + x[2])
        mid1 = 0.5 * (x[1] + x[3])
        v = mid1 - mid0
        L = float(np.linalg.norm(v))
        if L <= 0.0:
            raise ValueError("Cohesive2D: zero-length interface")
        t = v / L
        n = np.array([-t[1], t[0]])
        return np.array([t, n]), L

    def _jump_operator(self, s):
        """(2, 8) matrix J(s) with global jump = J @ u_elem at parametric point s."""
        N = np.array([1.0 - s, s])
        J = np.zeros((2, 8))
        for a in range(2):
            for k in range(2):
                J[k, 2 * a + k] = -N[a]            # minus face nodes 0, 1
                J[k, 2 * (a + 2) + k] = N[a]        # plus face nodes 2, 3
        return J

    # ---- state -------------------------------------------------------------------------------------------------
    def init_state(self):
        # The law arrives only through ``mat``, so the per-point law states are created lazily on first use; the
        # dict itself must be non-None because the solver skips elements whose state is None.
        return {"pts": None}

    @staticmethod
    def _law(mat):
        return mat["law"] if isinstance(mat, dict) else mat

    def _point_states(self, law, state):
        if state is None or state.get("pts") is None:
            return [law.init_state() for _ in range(2)]
        return state["pts"]

    # ---- response ---------------------------------------------------------------------------------------------
    def _traction_points(self, elem_coords, u_elem, mat, state, commit=False):
        law = self._law(mat)
        pstate = self._point_states(law, state)
        R, L = self._frame(elem_coords, u_elem)
        s_pts, w_pts = self._points()
        out = []
        for i, (s, w) in enumerate(zip(s_pts, w_pts)):
            J = self._jump_operator(s)
            delta = R @ (J @ np.asarray(u_elem, dtype=float))
            if commit and getattr(law, "supports_commit", False):
                T, st = law.traction(delta, pstate[i], commit=True)
            else:
                T, st = law.traction(delta, pstate[i])
            out.append((s, w, J, delta, T, st))
        return R, L, out

    def internal_force(self, elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs):
        R, L, pts = self._traction_points(elem_coords, u_elem, mat, state)
        f = np.zeros(8)
        for s, w, J, delta, T, st in pts:
            f += (J.T @ (R.T @ T)) * w * L * thickness
        return f

    def tangent_stiffness(self, elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs):
        law = self._law(mat)
        pstate = self._point_states(law, state)
        u_elem = np.asarray(u_elem, dtype=float)
        if self.finite_rotation:
            K = np.zeros((8, 8))
            for j in range(8):
                h = 1e-7 * max(1.0, abs(u_elem[j]))
                up = u_elem.copy(); up[j] += h
                um = u_elem.copy(); um[j] -= h
                K[:, j] = (self.internal_force(elem_coords, up, mat, thickness, state)
                           - self.internal_force(elem_coords, um, mat, thickness, state)) / (2.0 * h)
            return 0.5 * (K + K.T) if np.allclose(K, K.T, atol=1e-6 * np.abs(K).max()) else K
        R, L = self._frame(elem_coords, u_elem)
        s_pts, w_pts = self._points()
        K = np.zeros((8, 8))
        for i, (s, w) in enumerate(zip(s_pts, w_pts)):
            J = self._jump_operator(s)
            delta = R @ (J @ u_elem)
            Dt = law.tangent(delta, pstate[i])
            B = R @ J
            K += (B.T @ Dt @ B) * w * L * thickness
        return K

    def commit_state(self, elem_coords, u_elem, mat, state, thickness=1.0):
        _, _, pts = self._traction_points(elem_coords, u_elem, mat, state, commit=True)
        return {"pts": [p[5] for p in pts]}

    def stiffness(self, elem_coords, mat, thickness=1.0, **kwargs):
        return self.tangent_stiffness(elem_coords, np.zeros(8), mat, thickness)

    # ---- mass / critical step ---------------------------------------------------------------------------------
    def mass(self, elem_coords, rho_matrix=None, thickness=1.0):
        return np.zeros((8, 8))

    def lumped_mass(self, elem_coords, rho_matrix=None, thickness=1.0):
        return np.zeros((8, 8))

    def critical_stiffness(self, elem_coords, mat, thickness=1.0):
        """Largest eigenvalue of the undamaged tangent (for explicit critical time step estimates)."""
        K = self.stiffness(elem_coords, mat, thickness)
        return float(np.linalg.eigvalsh(K).max())

    def dissipated_energy(self, elem_coords, state, thickness=1.0):
        """Energy dissipated so far in this element (sum over points of ``G w L thickness``); needs a law that
        tracks ``G`` in its state (``BilinearCohesiveLaw``). Zero for a fresh state or a law without ``G``."""
        if state is None or state.get("pts") is None:
            return 0.0
        _, L = self._frame(elem_coords, np.zeros(8))
        _, w = self._points()
        return float(sum(st.get("G", 0.0) * wi for st, wi in zip(state["pts"], w)) * L * thickness)

    def dissipation_trial(self, elem_coords, u_elem, mat, state, thickness=1.0):
        """Energy that would be dissipated in this element if ``u_elem`` were committed from ``state``:
        ``sum_p w_p L t (G_trial - G_committed)``. Needs a law that tracks ``G`` (``BilinearCohesiveLaw``)."""
        law = self._law(mat)
        pstate = self._point_states(law, state)
        R, L = self._frame(elem_coords, u_elem)
        s_pts, w_pts = self._points()
        total = 0.0
        for i, (s, w) in enumerate(zip(s_pts, w_pts)):
            delta = R @ (self._jump_operator(s) @ np.asarray(u_elem, dtype=float))
            _, new = law.traction(delta, pstate[i], commit=True) if getattr(law, "supports_commit", False) \
                else law.traction(delta, pstate[i])
            total += (new["G"] - pstate[i]["G"]) * w
        return float(total * L * thickness)

    # ---- post-processing --------------------------------------------------------------------------------------
    def damage(self, state):
        """Mean damage over the integration points (0 intact, 1 failed); 0 for a fresh state."""
        if state is None or state.get("pts") is None:
            return 0.0
        return float(np.mean([st.get("D", 0.0) for st in state["pts"]]))

    def separation(self, elem_coords, u_elem):
        """Local (tangential, normal) separation at the two integration points, shape (2, 2)."""
        R, _ = self._frame(elem_coords, u_elem)
        s_pts, _ = self._points()
        u_elem = np.asarray(u_elem, dtype=float)
        return np.array([R @ (self._jump_operator(s) @ u_elem) for s in s_pts])


def cohesive_dissipated_energy(fesystem, thickness=1.0):
    """Total energy dissipated by every ``Cohesive2D`` block of an ``FESystem`` (from the committed state), for the
    explicit driver's energy ledger: ``solve_transient_explicit_nonlinear(..., ledger=True,
    dissipation=cohesive_dissipated_energy)``. Zero if the system has no state (``init_state`` not called)."""
    if fesystem.state is None:
        return 0.0
    total = 0.0
    for name, formulation, connectivity in fesystem._blocks:
        if not isinstance(formulation, Cohesive2D):
            continue
        for conn, st in zip(connectivity, fesystem.state[name]):
            total += formulation.dissipated_energy(fesystem.mesh.nodes[conn], st, thickness)
    return total


def dissipation_and_gradient(fesystem, u_full, mat, thickness=1.0, rel_step=1e-6):
    """Trial dissipated energy of all ``Cohesive2D`` blocks at the full displacement vector ``u_full`` (relative to the
    committed states) and its gradient with respect to ``u_full`` (central differences per element, so the cost is
    16 element evaluations per interface element). Used by dissipation-based path following (item 228)."""
    gamma = 0.0
    grad = np.zeros(fesystem.n_dof)
    for name, formulation, connectivity in fesystem._blocks:
        if not isinstance(formulation, Cohesive2D):
            continue
        block_mat = fesystem._per_block_arg(mat, name)
        for conn, st in zip(connectivity, fesystem.state[name]):
            coords = fesystem.mesh.nodes[conn]
            g = fesystem._global_dofs(conn)
            ue = np.asarray(u_full[g], dtype=float)
            gamma += formulation.dissipation_trial(coords, ue, block_mat, st, thickness)
            for j in range(8):
                h = rel_step * max(abs(ue[j]), 1e-3)
                up = ue.copy(); up[j] += h
                um = ue.copy(); um[j] -= h
                grad[g[j]] += (formulation.dissipation_trial(coords, up, block_mat, st, thickness)
                               - formulation.dissipation_trial(coords, um, block_mat, st, thickness)) / (2.0 * h)
    return gamma, grad
