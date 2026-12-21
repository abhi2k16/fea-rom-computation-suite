# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
delamination.py -- delamination benchmark models and analytical references for the cohesive interface element
(item 159, first part): double cantilever beam (DCB, mode I) model and runner, plus beam-theory references for the
DCB and the end-notched flexure (ENF) test. The ENF finite-element model, the mixed-mode bending (MMB) test and the
three-problem set of the source paper are not built yet.

``dcb_model`` builds a plane-stress ``FESystem`` (two stacked arms of ``Quad4PlaneStressTL`` plus a ``Cohesive2D``
interface block, the pre-crack being unbonded duplicated nodes); ``run_dcb`` drives it with a prescribed opening.
Beam-theory references (Euler-Bernoulli arms, no shear, no crack-front rotation):

  DCB, two arms of thickness ``h``, width ``B``, crack length ``a`` from the load line:
      C = 8 a^3 / (E B h^3),   G = 12 P^2 a^2 / (E B^2 h^3),   P_c = sqrt(G_Ic E B^2 h^3 / (12 a^2))
  ENF, total thickness ``2h``, half span ``L``, central load P:
      C = (3 a^3 + 2 L^3) / (8 E B h^3),   G = 9 P^2 a^2 / (16 E B^2 h^3)

Both satisfy ``G = P^2/(2B) dC/da``.

References (methods in this module are adopted from):
  - A. Turon, C. G. Davila, P. P. Camanho, J. Costa (2007), Eng. Fract. Mech. 74:1665-1682
  - ASTM D5528 (DCB), ASTM D7905 (ENF); beam-theory formulas as in the standard text on fracture of composites
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .elements.cohesive import Cohesive2D
from .elements.nonlinear_solids import Quad4PlaneStressTL
from .material import D_plane_stress, Material
from .mesh import MultiBlockMesh
from .solver import FESystem


# ----------------------------------------------------------------------------- analytical references
def dcb_compliance(a, E, h, B=1.0):
    """Opening-displacement compliance (total opening / load) of a DCB with arm thickness h."""
    return 8.0 * a ** 3 / (E * B * h ** 3)


def dcb_energy_release_rate(P, a, E, h, B=1.0):
    return 12.0 * P ** 2 * a ** 2 / (E * B ** 2 * h ** 3)


def dcb_critical_load(G_c, a, E, h, B=1.0):
    return float(np.sqrt(G_c * E * B ** 2 * h ** 3 / (12.0 * a ** 2)))


def enf_compliance(a, L, E, h, B=1.0):
    """Mid-span deflection / load of an ENF specimen (total thickness 2h, half span L, crack length a)."""
    return (3.0 * a ** 3 + 2.0 * L ** 3) / (8.0 * E * B * h ** 3)


def enf_energy_release_rate(P, a, E, h, B=1.0):
    return 9.0 * P ** 2 * a ** 2 / (16.0 * E * B ** 2 * h ** 3)


def enf_critical_load(G_c, a, E, h, B=1.0):
    return float(np.sqrt(16.0 * G_c * E * B ** 2 * h ** 3 / (9.0 * a ** 2)))


# ----------------------------------------------------------------------------- models
def _two_arm_mesh(length, h, a0, n_x, n_y, x_coords=None):
    """Nodes/elements of two stacked arms with duplicated nodes on y = 0. Returns (nodes, lo, up, interface)."""
    xs = np.linspace(0.0, length, n_x + 1) if x_coords is None else np.asarray(x_coords, dtype=float)
    n_x = len(xs) - 1
    ys_lo = np.linspace(-h, 0.0, n_y + 1)
    ys_up = np.linspace(0.0, h, n_y + 1)
    nodes = []
    idx_lo, idx_up = {}, {}
    for j, y in enumerate(ys_lo):
        for i, x in enumerate(xs):
            idx_lo[i, j] = len(nodes); nodes.append((x, y))
    for j, y in enumerate(ys_up):
        for i, x in enumerate(xs):
            idx_up[i, j] = len(nodes); nodes.append((x, y))
    quad = lambda idx, i, j: [idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]]
    lo = np.array([quad(idx_lo, i, j) for j in range(n_y) for i in range(n_x)])
    up = np.array([quad(idx_up, i, j) for j in range(n_y) for i in range(n_x)])
    xm = 0.5 * (xs[:-1] + xs[1:])
    iface = np.array([[idx_lo[i, n_y], idx_lo[i + 1, n_y], idx_up[i, 0], idx_up[i + 1, 0]]
                      for i in range(n_x) if xm[i] > a0])
    return np.array(nodes), lo, up, iface, idx_lo, idx_up


def dcb_model(length=50.0, h=1.5, a0=25.0, n_x=100, n_y=3, E=135000.0, nu=0.0, G_Ic=0.28, t_n=60.0, K=1e6,
              law=None, residual_stiffness=1e-8, viscosity=0.0, unit_load=False, robust=False, x_coords=None):
    """DCB: arms clamped at x = length; the pre-crack-face nodes at x = 0 are the loaded nodes: ``unit_load=True`` applies equal and opposite unit
    loads there (arc-length / load control), otherwise use ``run_dcb`` (opening control). Returns ``(fes, mat, info)`` with
    ``robust=True`` selects the law preset of item 228: C1 onset rounding (``smoothing=0.5``), C1 closure
    (``closure_width = 3 t_n / K``), smooth loading/unloading switch (``irreversibility_smoothing=0.05``) and a
    small viscosity 0.05; without it the plain law's Newton iteration cycles at the damage onset. Returns
    ``info = {"top": node, "bottom": node, "law": law, "a0": a0, "h": h, "E": E}``."""
    from .materials.cohesive_laws import BilinearCohesiveLaw
    nodes, lo, up, iface, idx_lo, idx_up = _two_arm_mesh(length, h, a0, n_x, n_y, x_coords)
    if law is None:
        extra = {}
        if robust:                                   # the item-228 preset that completes the DCB (see run_dcb)
            extra = dict(smoothing=0.5, closure_width=3.0 * t_n / K, irreversibility_smoothing=0.05)
            viscosity = viscosity if viscosity > 0.0 else 0.05
        law = BilinearCohesiveLaw(K=K, t_n=t_n, t_s=t_n, G_Ic=G_Ic, G_IIc=G_Ic, residual_stiffness=residual_stiffness,
                                  viscosity=viscosity, **extra)
    mesh = MultiBlockMesh(nodes=nodes, blocks={"lo": lo, "up": up, "if": iface}, dim=2)
    fes = FESystem(mesh, {"lo": Quad4PlaneStressTL(), "up": Quad4PlaneStressTL(), "if": Cohesive2D()}, sparse=False)
    n_x = len(np.unique(nodes[:, 0])) - 1 if x_coords is not None else n_x
    clamp = [idx_lo[n_x, j] for j in range(n_y + 1)] + [idx_up[n_x, j] for j in range(n_y + 1)]
    fes.fix_dofs(clamp, [0, 1])
    top, bot = idx_up[0, 0], idx_lo[0, n_y]
    if unit_load:                                    # reference load for load / arc-length control
        fes.add_nodal_force([top], 1, 1.0)
        fes.add_nodal_force([bot], 1, -1.0)
    fes.init_state()
    D = D_plane_stress(Material(E=E, nu=nu))
    l_cz = E * G_Ic / t_n ** 2          # cohesive-zone length estimate (E G_c / tau^2); the ligament should be several times longer
    return fes, {"lo": D, "up": D, "if": law}, {"top": top, "bottom": bot, "law": law, "a0": a0, "h": h, "E": E,
                                               "l_cz": l_cz, "ligament": length - a0}


def graded_x(length, a0, h_fine, front=5.0, reach=35.0, n_coarse_left=4, h_coarse_right=3.0):
    """x coordinates: coarse up to ``a0 - front``, uniform ``h_fine`` on ``[a0 - front, a0 + reach]`` (``a0`` is a node),
    coarse again to ``length``. Use with ``dcb_model(x_coords=...)``."""
    left = np.linspace(0.0, a0 - front, n_coarse_left + 1)[:-1]
    n_f = int(round((reach + front) / h_fine))
    fine = (a0 - front) + np.arange(n_f + 1) * ((reach + front) / n_f)
    n_r = max(1, int(round((length - fine[-1]) / h_coarse_right)))
    right = np.linspace(fine[-1], length, n_r + 1)[1:]
    return np.concatenate([left, fine, right])


def run_dcb(fes, mat, info, openings, tol=1e-6, max_iter=40, **kwargs):
    """Opening-controlled DCB: prescribes ``u_top = -u_bottom = opening / 2`` through a linear constraint and
    returns ``(U, P)`` with the displacement history in the constraint-reduced coordinates (use the returned
    ``es.expand``) -- here ``(es, U_full, P)``: the eliminated system, full-vector displacement history and the
    load P per unit width. ``openings`` are the total opening displacements of the two load points.
    Opening control is stable up to the crack lengths of a DCB; arc length is not used because the global norm is
    dominated by the arm tips (see item 228)."""
    from . import nonlinear_solver as nls
    fes.add_constraint([(info["top"], 1, 1.0), (info["bottom"], 1, 1.0)])
    es = fes.eliminate_constraints()
    q = int(np.flatnonzero(es.independent_dofs == 2 * info["top"] + 1)[0])
    targets = 0.5 * np.asarray(openings, dtype=float)
    Uq, R = nls.solve_nonlinear_displacement_control(es, mat, q, targets, tol=tol, max_iter=max_iter, **kwargs)
    # the reaction at the independent DOF is f_top - f_bottom = 2 P
    return es, es.expand(Uq), 0.5 * np.asarray(R)


DEBUG = False


def run_dcb_dissipation(fes, mat, info, du0, d_gamma, max_dissipation, onset=1e-3, tol=1e-6, max_iter=40,
                        max_steps=2000):
    """DCB (or any single-load-point interface problem) followed with dissipation-based path following.

    Displacement control with half-opening steps ``du0`` until the dissipated energy exceeds ``onset * d_gamma``,
    then steps of prescribed dissipated energy ``d_gamma`` (Gutierrez 2004; Verhoosel, Remmers, Gutierrez, de Borst
    2009): the controlled opening becomes an unknown and the constraint is ``Gamma(u) - Gamma_committed = d_gamma``,
    solved with Newton on the bordered system. The path can pass limit points and snap-backs of the load-point
    displacement that displacement control (and the global arc-length norm) cannot. Stops when the dissipated
    energy reaches ``max_dissipation``. Returns ``(es, U, P, gamma)``: eliminated system, full displacement history,
    load P per unit width and cumulative dissipated energy per step (including a leading zero state)."""
    from .elements.cohesive import dissipation_and_gradient
    fes.add_constraint([(info["top"], 1, 1.0), (info["bottom"], 1, 1.0)])
    es = fes.eliminate_constraints()
    q = int(np.flatnonzero(es.independent_dofs == 2 * info["top"] + 1)[0])
    free = np.array([d for d in range(es.n_dof) if d != q])
    x = np.zeros(es.n_dof)
    Us, Ps, Gs = [es.expand(x)], [0.0], [0.0]
    gamma_tot = 0.0
    T = es.T.tocsr()

    def residual(xx):
        F = es.assemble_internal_force(xx, mat)
        return -F[free], F

    d_cur = d_gamma
    lam_step = du0
    n_cut = 0

    def disp_step(x0):
        xs = x0.copy(); xs[q] += du0
        for it in range(max_iter):
            Rr, F = residual(xs)
            if np.linalg.norm(Rr) < tol:
                return xs
            K = es.assemble_tangent_stiffness(xs, mat)
            xs[free] += np.linalg.solve(K[np.ix_(free, free)], Rr)
        return None

    def diss_step(x0, dg, lam0):
        """One dissipation-controlled step from the committed state; None if Newton fails."""
        xs = x0.copy(); xs[q] += lam0
        K = es.assemble_tangent_stiffness(xs, mat)
        try:
            vq = np.linalg.solve(K[np.ix_(free, free)], -K[free, q])
        except np.linalg.LinAlgError:
            return None
        xs[free] += vq * lam0
        r0 = None
        for it in range(max_iter):
            Rr, F = residual(xs)
            gam, gfull = dissipation_and_gradient(es.fes, es.expand(xs), mat)
            gred = T.T @ gfull
            g = gam - dg
            rn = np.linalg.norm(Rr)
            r0 = rn if r0 is None else r0
            if DEBUG and dg < 2e-3:
                print('     dg %.2e it %d |R| %.3g g %.3g |gred| %.3g lam %.5f' % (dg, it, rn, g, np.linalg.norm(gred), xs[q]))
            if not np.isfinite(rn) or rn > 1e4 * max(r0, 1.0) or abs(g) > 1e3 * dg:
                return None
            if rn < tol and abs(g) < 1e-8 * dg:
                return xs
            K = es.assemble_tangent_stiffness(xs, mat)
            n = len(free)
            A = np.zeros((n + 1, n + 1))
            A[:n, :n] = K[np.ix_(free, free)]
            A[:n, n] = K[free, q]
            A[n, :n] = gred[free]
            A[n, n] = gred[q]
            try:
                sol = np.linalg.solve(A, np.concatenate([Rr, [-g]]))
            except np.linalg.LinAlgError:
                return None
            xs[free] += sol[:n]
            xs[q] += sol[n]
        return None

    for _ in range(max_steps):
        if gamma_tot >= max_dissipation:
            break
        if gamma_tot < onset * d_gamma:
            xs = disp_step(x)
            if xs is None:
                raise RuntimeError("run_dcb_dissipation: displacement-controlled phase did not converge")
        else:
            xs = None
            while xs is None:
                xs = diss_step(x, d_cur, lam_step)
                if xs is None:
                    d_cur *= 0.5
                    n_cut += 1
                    if d_cur < 1e-4 * d_gamma:
                        raise RuntimeError(f"run_dcb_dissipation: step cut back below 1e-4 d_gamma at Gamma={gamma_tot:.4g}")
            d_cur = min(d_gamma, d_cur * 1.5)
        lam_step = xs[q] - x[q]
        gam, _ = dissipation_and_gradient(es.fes, es.expand(xs), mat)
        es.commit_all_states(xs, mat)
        gamma_tot += gam
        x = xs
        _, F = residual(x)
        Us.append(es.expand(x)); Ps.append(0.5 * F[q]); Gs.append(gamma_tot)
        if DEBUG:
            print('  step', len(Ps) - 1, 'Gamma %.4f lam %.5f P %.4f d_cur %.4g' % (gamma_tot, x[q], 0.5 * F[q], d_cur))
    run_dcb_dissipation.n_cutbacks = n_cut
    return es, np.array(Us), np.array(Ps), np.array(Gs)
