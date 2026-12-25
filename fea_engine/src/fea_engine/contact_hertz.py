# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
contact_hertz.py -- closed-form 2-D (line) Hertz and wedge contact, and
an exact Signorini solve of a plane-strain block against a rigid
parabolic or wedge profile.

The Hertz line-contact pressure and half-width are well-defined for a
given load P (force per unit thickness). The approach δ of an infinite
half-space is not (logarithmic kernel); this module therefore drives
the punch by a prescribed indent on a *finite* block, reads P from the
contact reactions, and compares a and p(x) to the closed form at that
P. That is a stronger check than fitting a from the FE patch and then
plotting theory at that a.

Plane strain uses E* = E / (1 - nu^2). The bulk is Quad4 with
D_plane_strain (same B as Quad4PlaneStress). Contact is the package
Lagrange multiplier LCP (solve_contact_static), not penalty.

References (closed forms in this module are adopted from):
  - K. L. Johnson (1985), Contact Mechanics, Cambridge Univ. Press,
    Ch. 4 (Hertz line contact) and Ch. 5 (wedge)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass

import numpy as np

from .contact_solvers import solve_contact_static
from .material import Material, D_plane_strain
from .mesh import graded_partition, rectangle_mesh_from_partitions
from .solver import FESystem
from .elements import Quad4PlaneStress

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def e_star(E, nu, plane_strain=True):
    """Effective modulus for a rigid punch on an elastic body.

    Plane strain: E / (1 - nu^2). Plane stress: E.
    """
    E, nu = float(E), float(nu)
    if plane_strain:
        return E / (1.0 - nu * nu)
    return E


def hertz_line_half_width(P, R, Estar):
    """Contact half-width a for a rigid cylinder of radius R on a flat
    elastic body, load P per unit thickness (Johnson 1985, eq. 4.43)."""
    P, R, Estar = float(abs(P)), float(R), float(Estar)
    if P <= 0.0:
        return 0.0
    return float(np.sqrt(4.0 * P * R / (np.pi * Estar)))


def hertz_line_peak(P, a):
    """Peak Hertz pressure p0 = 2 P / (pi a)."""
    P, a = float(abs(P)), float(a)
    if a <= 0.0:
        return 0.0
    return float(2.0 * P / (np.pi * a))


def hertz_line_pressure(x, P, R, Estar):
    """p(x) = p0 sqrt(1 - (x/a)^2) on |x| <= a, else 0."""
    x = np.asarray(x, float)
    a = hertz_line_half_width(P, R, Estar)
    p0 = hertz_line_peak(P, a)
    p = np.zeros_like(x)
    if a <= 0.0:
        return p
    inside = np.abs(x) <= a
    p[inside] = p0 * np.sqrt(np.clip(1.0 - (x[inside] / a) ** 2, 0.0, None))
    return p


def _wedge_I():
    """∫_0^1 arccosh(1/u) du, finite (the integrand ~ ln(2/u) at 0)."""
    u = np.linspace(1e-10, 1.0, 20001)
    return float(_trapezoid(np.arccosh(1.0 / u), u))


_WEDGE_I = None


def wedge_load_from_a(a, theta, Estar):
    """Full line-load P for a rigid wedge of slope tan(theta) and
    half-width a, consistent with p = (E* tanθ / π) arccosh(a/|x|)."""
    global _WEDGE_I
    if _WEDGE_I is None:
        _WEDGE_I = _wedge_I()
    a, theta, Estar = float(a), float(theta), float(Estar)
    return float(2.0 * (Estar * np.tan(theta) / np.pi) * a * _WEDGE_I)


def wedge_half_width(P, theta, Estar):
    """Invert wedge_load_from_a."""
    P, theta, Estar = float(abs(P)), float(theta), float(Estar)
    if P <= 0.0:
        return 0.0
    global _WEDGE_I
    if _WEDGE_I is None:
        _WEDGE_I = _wedge_I()
    return float(P * np.pi / (2.0 * Estar * np.tan(theta) * _WEDGE_I))


def wedge_pressure(x, a, theta, Estar):
    """Johnson small-slope wedge: p = (E* tanθ / π) arccosh(a/|x|) on 0<|x|<=a."""
    x = np.asarray(x, float)
    a, theta, Estar = float(a), float(theta), float(Estar)
    p = np.zeros_like(x)
    if a <= 0.0:
        return p
    inside = (np.abs(x) > 0.0) & (np.abs(x) <= a)
    p[inside] = (Estar * np.tan(theta) / np.pi) * np.arccosh(
        np.clip(a / np.abs(x[inside]), 1.0, None)
    )
    return p


@dataclass
class IndentResult:
    """Exact Signorini indent of a plane-strain block.

    P is the *full* line-load (both sides of x=0) per unit thickness.
    a_fe is the largest |x| of a node with lam > 1e-8 * max(lam).
    pressure is lam / tributary length on the contact edge (half-model).
    """
    mesh: object
    U: np.ndarray
    x: np.ndarray
    lam: np.ndarray
    pressure: np.ndarray
    gap: np.ndarray
    P: float
    a_fe: float
    delta: float
    n_active: int


def halfspace_block_mesh(W, H, nx=32, ny=16, grade_x=2.0, grade_y=1.6):
    """Quad4 block [0,W] x [0,H], nodes clustered at x=0 and y=H (contact)."""
    x = graded_partition(0.0, W, nx, grade=grade_x, dense_at="start")
    y = graded_partition(0.0, H, ny, grade=grade_y, dense_at="end")
    return rectangle_mesh_from_partitions(x, y)


def _tributary(x):
    """Nodal tributary lengths along a sorted 1-D edge."""
    x = np.asarray(x, float)
    t = np.zeros_like(x)
    if len(x) == 1:
        return t
    t[0] = 0.5 * (x[1] - x[0])
    t[-1] = 0.5 * (x[-1] - x[-2])
    t[1:-1] = 0.5 * (x[2:] - x[:-2])
    return np.abs(t)


def indent_profile(mesh, profile, delta, *, E, nu, thickness=1.0, method="active_set"):
    """Indent the top edge y=max by ``delta`` against a rigid profile(x).

    profile(x) is the *clearance* at zero indent (parabola: x^2/(2R),
    wedge: |x| tanθ). Constraint on each free top uy:

        - u_y  >=  delta - profile(x)

    so the surface cannot rise through the lowered punch. Bottom edge
    fixed; x=0 rollers (symmetry). Returns IndentResult on the half-model.
    """
    top_y = float(np.max(mesh.nodes[:, 1]))
    bottom_y = float(np.min(mesh.nodes[:, 1]))
    D = D_plane_strain(Material(E=float(E), nu=float(nu)))
    fs = FESystem(mesh, Quad4PlaneStress(), thickness=thickness, sparse=False)
    fs.assemble_stiffness(D)
    bottom = mesh.nodes_on_line(1, bottom_y)
    left = mesh.nodes_on_line(0, 0.0)
    fs.fix_dofs(bottom, [0, 1])
    fs.fix_dofs(left, [0])
    rs = fs.form_linear_system()
    K = np.asarray(rs.K, float)
    f = np.zeros(rs.n_free)

    top = mesh.nodes_on_line(1, top_y)
    order = np.argsort(mesh.nodes[top, 0])
    top = np.asarray(top)[order]
    x = mesh.nodes[top, 0]
    uy = np.array([fs._global_dofs([int(n)])[1] for n in top], dtype=int)
    free_index = {int(d): i for i, d in enumerate(rs.free)}
    cols, cvals, keep = [], [], []
    for k, gdof in enumerate(uy):
        j = free_index.get(int(gdof))
        if j is None:
            continue
        cols.append(j)
        cvals.append(float(delta) - float(profile(x[k])))
        keep.append(k)
    keep = np.asarray(keep, dtype=int)
    x = x[keep]
    top = top[keep]
    m = len(cols)
    B = np.zeros((m, rs.n_free))
    for i, j in enumerate(cols):
        B[i, j] = -1.0
    c = np.asarray(cvals, float)
    result = solve_contact_static(K, f, B, c, method=method)
    U = rs.expand(result.u)
    lam = np.asarray(result.lam, float)
    trib = _tributary(x)
    pressure = np.zeros_like(lam)
    ok = trib > 0.0
    pressure[ok] = lam[ok] / trib[ok]
    lam_max = float(np.max(lam)) if lam.size else 0.0
    active = lam > 1e-8 * max(lam_max, 1.0)
    a_fe = float(np.max(np.abs(x[active]))) if np.any(active) else 0.0
    # Full line-load: mirror the half-model, do not double the x=0 node.
    on_axis = np.abs(x) <= 1e-14 * max(float(np.max(np.abs(x))), 1.0)
    P = float(np.sum(lam[on_axis]) + 2.0 * np.sum(lam[~on_axis]))
    return IndentResult(
        mesh=mesh, U=U, x=x, lam=lam, pressure=pressure, gap=result.gap,
        P=P, a_fe=a_fe, delta=float(delta), n_active=int(np.sum(active)),
    )


def indent_hertz_cylinder(R, delta, *, W=None, H=None, E=2.1e5, nu=0.3,
                          nx=36, ny=18, **kw):
    """Parabolic (Hertz) profile x^2/(2R) on a graded half-block."""
    R = float(R)
    W = 8.0 if W is None else float(W)
    H = 8.0 if H is None else float(H)
    mesh = halfspace_block_mesh(W, H, nx=nx, ny=ny)

    def profile(xi):
        return (float(xi) ** 2) / (2.0 * R)

    return indent_profile(mesh, profile, delta, E=E, nu=nu, **kw)


def indent_wedge(theta, delta, *, W=None, H=None, E=2.1e5, nu=0.3,
                 nx=36, ny=18, **kw):
    """Wedge clearance |x| tan(theta)."""
    theta = float(theta)
    slope = np.tan(theta)
    W = 4.0 if W is None else float(W)
    H = 4.0 if H is None else float(H)
    mesh = halfspace_block_mesh(W, H, nx=nx, ny=ny)

    def profile(xi):
        return abs(float(xi)) * slope

    return indent_profile(mesh, profile, delta, E=E, nu=nu, **kw)
