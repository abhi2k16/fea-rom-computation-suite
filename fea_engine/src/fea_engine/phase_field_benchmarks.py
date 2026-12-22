# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field benchmark set and reproducibility protocol (item 231).

Single-edge-notched square plate (SENT) in tension and shear (Miehe, Hofacker &
Welschinger 2010), with a Griffith/LEFM onset reference computed from the
package's own interaction integrals (``fracture.fracture_parameters``), so
that phase-field results are always reported next to a sharp-crack value.

Every run returns a :class:`BenchmarkRecord` holding what must be reported to
make a phase-field result reproducible: internal length ``ell``, mesh size and
``h/ell``, element type, pre-crack treatment, energy functional and split,
irreversibility treatment, solver and tolerances, step schedule, wall time and
iteration counts.  ``record.to_json()`` serialises it.

Units: mm, kN, kN/mm^2 (E = 210 GPa = 210 kN/mm^2, Gc = 2.7 N/mm = 2.7e-3 kN/mm).

References (methods in this module are adopted from)
----------------------------------------------------
- Miehe, Hofacker & Welschinger (2010) CMAME 199:2765 (SENT tension/shear).
- Miehe, Welschinger & Hofacker (2010) IJNME 83:1273.
- Rice (1968); Shih, Moran & Nakamura (1986) (J and interaction integral, via
  ``fracture_parameters``).
"""
from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
from scipy.sparse.linalg import spsolve

from .fracture import fracture_parameters, slit_rectangle_mesh
from .phase_field import PhaseFieldFE, run_displacement_control

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["BenchmarkRecord", "build_sent", "default_schedule", "run_sent",
           "griffith_reference", "crack_path", "convergence_study"]


@dataclasses.dataclass
class BenchmarkRecord:
    name: str
    loading: str
    model: str
    split: str
    irreversibility: str
    solver: str
    E: float
    nu: float
    Gc: float
    ell: float
    h: float
    h_over_ell: float
    element: str
    n_elements: int
    precrack: str
    plane: str
    k_residual: float
    tolerances: dict
    schedule: dict
    results: dict = dataclasses.field(default_factory=dict)

    def to_json(self):
        def conv(o):
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(type(o))
        return json.dumps(dataclasses.asdict(self), default=conv, indent=1)


def build_sent(n=30, loading="tension", ell=None, model="AT2", split="spectral",
               irreversibility="history", E=210.0, nu=0.3, Gc=2.7e-3, k=1e-8,
               ell_over_h=2.0, ft=None):
    """Unit square, horizontal notch from the left edge to the plate centre,
    modelled as a slit (nodes duplicated; the notch faces are traction-free
    and the damage field is free there).  ``n x n`` uniform Quad4 cells,
    ``ell = ell_over_h * h`` unless given.

    Tension: bottom edge clamped, top edge ``u_y = amp`` (``u_x`` free).
    Shear: bottom clamped, top edge ``u_x = amp`` and ``u_y = 0``.
    Returns ``(model, fixed_dofs, fixed_vals, load_dofs, pattern, record)``.
    """
    if loading not in ("tension", "shear"):
        raise ValueError("loading must be 'tension' or 'shear'")
    nodes, el, tips = slit_rectangle_mesh(0, 1, 0, 1, n, n, (0, 0.5))
    h = 1.0 / n
    ell = ell_over_h * h if ell is None else float(ell)
    m = PhaseFieldFE(nodes, el, E, nu, Gc, ell, model=model, split=split,
                     irreversibility=irreversibility, k=k, ft=ft)
    bot = np.flatnonzero(nodes[:, 1] < 1e-12)
    top = np.flatnonzero(nodes[:, 1] > 1 - 1e-12)
    if loading == "tension":
        fixed = np.r_[2 * bot, 2 * bot + 1]
        load = 2 * top + 1
    else:
        fixed = np.r_[2 * bot, 2 * bot + 1, 2 * top + 1]
        load = 2 * top
    rec = BenchmarkRecord(
        name=f"SENT-{loading}", loading=loading, model=model.upper(), split=split,
        irreversibility=irreversibility, solver="", E=E, nu=nu, Gc=Gc, ell=ell, h=h,
        h_over_ell=h / ell, element="Quad4 (2x2 Gauss)", n_elements=len(el),
        precrack="geometric slit (duplicated nodes), d free", plane="strain",
        k_residual=k, tolerances={}, schedule={})
    return m, fixed, np.zeros(len(fixed)), load, np.ones(len(load)), rec


def default_schedule(loading="tension", ell_over_h=2.0, n=30):
    """Coarse increments to 4e-3 mm (tension) then fine ones through failure."""
    if loading == "tension":
        return np.r_[np.linspace(0, 4e-3, 9)[1:], np.arange(4.2e-3, 9e-3 + 1e-12, 2e-4)]
    return np.r_[np.linspace(0, 6e-3, 7)[1:], np.arange(6.2e-3, 2.0e-2 + 1e-12, 2e-4)]


def crack_path(m, threshold=0.9):
    """Nodes with d > threshold ordered by x, and the angle (deg, measured from
    +x) of the line from the notch tip (0.5, 0.5) to the damaged node farthest
    from the tip."""
    idx = np.flatnonzero(m.d > threshold)
    pts = m.nodes[idx]
    if len(pts) == 0:
        return pts, float("nan")
    tip = np.array([0.5, 0.5])
    far = pts[np.argmax(np.linalg.norm(pts - tip, axis=1))]
    v = far - tip
    return pts[np.argsort(pts[:, 0])], float(np.degrees(np.arctan2(v[1], v[0])))


def griffith_reference(n=30, E=210.0, nu=0.3, Gc=2.7e-3, loading="tension"):
    """Sharp-crack LEFM onset for the SENT geometry: elastic solve (d = 0) with
    unit top displacement, K_I/K_II/J by the interaction integral, and the
    Griffith displacement ``amp_c = sqrt(Gc / J1)`` (``J ~ amp^2``) with the
    corresponding force.  Plane strain."""
    m, fixed, fv, load, pat, _ = build_sent(n, loading, split="none", E=E, nu=nu, Gc=Gc)
    pd = np.r_[fixed, load]
    U = np.zeros(2 * m.nn)
    U[pd] = np.r_[fv, pat]
    free = m._free(pd)
    f, K = m.assemble_u(U, np.zeros(m.nn))
    U[free] += spsolve(K[free][:, free].tocsc(), -f[free])
    f = m.assemble_u(U, np.zeros(m.nn), want_K=False)
    res = fracture_parameters(m.nodes, m.elems, U, (0.5, 0.5), E=E, nu=nu,
                              plane_strain=True, r_inner=0.1, r_outer=0.25)
    J1 = res.J
    amp_c = float(np.sqrt(Gc / J1))
    stiff = float(f[load] @ pat)
    return {"K_I_per_unit": res.K_I, "K_II_per_unit": res.K_II, "J_per_unit_sq": J1,
            "amp_c": amp_c, "force_c": stiff * amp_c, "stiffness": stiff,
            "ratio_KII_KI": float(res.K_II / res.K_I) if res.K_I else float("nan")}


def run_sent(n=30, loading="tension", solver="staggered", schedule=None,
             tol_energy=1e-6, tol_d=1e-4, tol_res=1e-8, with_reference=True,
             run_kw=None, **build_kw):
    """Run one SENT case end to end and return ``(record, curves)``.

    ``record.results``: peak force/displacement, displacement of the first step
    at which the force has dropped below half the peak, final fracture energy,
    crack angle, solver iteration totals, wall time and (optionally) the
    Griffith reference with the ratio ``peak displacement / amp_c``.
    """
    run_kw = {} if run_kw is None else dict(run_kw)
    if solver in ("monolithic", "bfgs"):
        build_kw.setdefault("irreversibility", "bound")
    m, fixed, fv, load, pat, rec = build_sent(n, loading, **build_kw)
    sched = default_schedule(loading) if schedule is None else np.asarray(schedule)
    rec.solver = solver
    rec.tolerances = {"energy": tol_energy, "damage": tol_d, "residual": tol_res}
    rec.schedule = {"n_steps": int(len(sched)), "last": float(sched[-1]),
                    "min_increment": float(np.min(np.diff(np.r_[0, sched])))}
    t0 = time.time()
    r = run_displacement_control(m, fixed, load, pat, sched, solver=solver,
                                 fixed_vals=fv, tol_energy=tol_energy, tol_d=tol_d,
                                 tol_res=tol_res, **run_kw) if solver == "staggered" else \
        run_displacement_control(m, fixed, load, pat, sched, solver=solver,
                                 fixed_vals=fv, tol_res=tol_res, **run_kw)
    wall = time.time() - t0
    f, a = r["force"], r["amp"]
    ip = int(np.argmax(f))
    post = (f < 0.5 * f[ip]) & (a > a[ip])
    _, ang = crack_path(m)
    res = {"failed": bool(r["failed"]), "peak_force": float(f[ip]),
           "peak_amp": float(a[ip]),
           "failure_amp": float(a[np.argmax(post)]) if post.any() else float("nan"),
           "final_fracture_energy": float(r["fracture"][-1]) if len(f) else 0.0,
           "crack_angle_deg": ang, "total_iterations": int(np.sum(r["iters"])),
           "max_iterations_per_step": int(np.max(r["iters"])),
           "wall_seconds": wall}
    if with_reference:
        g = griffith_reference(n, rec.E, rec.nu, rec.Gc, loading)
        res["griffith"] = g
        res["peak_amp_over_griffith"] = res["peak_amp"] / g["amp_c"]
        res["peak_force_over_griffith"] = res["peak_force"] / g["force_c"]
    rec.results = res
    curves = {"amp": a, "force": f, "elastic": r["elastic"], "fracture": r["fracture"],
              "iters": r["iters"]}
    return rec, curves, m


def convergence_study(ns=(20, 30, 40), loading="tension", solver="staggered",
                      ell=None, **kw):
    """Peak force/displacement versus mesh size at FIXED ``ell`` (``ell`` defaults
    to the value used by the finest mesh with ``ell/h = 2``) so that the
    h-dependence is isolated from the ell-dependence.  Returns a list of
    records."""
    ell = 2.0 / max(ns) if ell is None else ell
    out = []
    for n in ns:
        rec, _, _ = run_sent(n, loading, solver, ell=ell, with_reference=False, **kw)
        out.append(rec)
    return out
