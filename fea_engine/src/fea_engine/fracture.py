# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fracture.py -- fracture parameters from a finite-element solution: the domain form of the J-integral and the
interaction integral for the mode I and mode II stress intensity factors (roadmap item 225).

SCOPE (first version). Two-dimensional, small-strain, linear elastic, isotropic; plane stress or plane strain;
Quad4, Quad8, Tri3 and Tri6 meshes (`to_quadratic_mesh` adds mid-edge nodes); straight crack near the tip; no body force, no thermal strain, traction-free crack faces.
The crack must be MODELLED as a slit: nodes on the two faces are distinct (duplicated), otherwise the strain
across the crack is smeared and the integral is meaningless. Not covered: 3-D fronts, curved cracks, graded or
nonlinear materials. Pressure on straight crack faces is supported through `face_pressure` (item 239); other
face loads are not.

METHOD. With the local frame (x1 along the crack, tip at the origin) and a weight function q equal to 1 on the
inner ring and 0 on the outer ring,

    J = integral over A of [ sigma_ij u_i,1 - W delta_1j ] q,j dA                       (domain form of the J-integral)

    I(1,2) = integral over A of [ sigma_ij u^aux_i,1 + sigma^aux_ij u_i,1 - W(1,2) delta_1j ] q,j dA,
    I(1,2) = (2 / E') ( K_I K_I^aux + K_II K_II^aux ),   W(1,2) = sigma_ij eps^aux_ij.

Taking the auxiliary field as the unit mode I and the unit mode II Williams field gives K_I = E' I(1,2) / 2 and
K_II likewise, and J = (K_I^2 + K_II^2) / E' is available as a consistency check.

LOADED CRACK FACES. If the faces carry the applied traction t_i (here a pressure p, t = -p n with n the outward normal
of the body), the divergence theorem leaves a boundary term on the faces inside the domain, where the face tangent is
x1 and n_1 = 0:  J = J_A - integral over the faces of q t_i u_i,1 ds, and I(1,2) = I_A - integral over the faces of
q t_i u^aux_i,1 ds (the auxiliary field is traction free). J_A and I_A are the domain integrals above. E' = E for plane stress and
E / (1 - nu^2) for plane strain.

T-STRESS. A third auxiliary field, the field of a unit point force along the crack at the tip (a Flamant-type radial
stress field that is traction free on the crack faces), gives the T-stress: with f = 1 the interaction integral of a
field whose tip stress parallel to the crack is T equals T / E', so T = E' I (derived symbolically; the circle
integral for a uniform sigma_11 = T returns T f / E' exactly). The same circle integral for a uniform sigma_22 = s
returns -s f / E', so the extracted quantity is sigma_11 - sigma_22 of the regular tip field. With traction-free faces
the regular sigma_22 is zero and the extraction is T. With a pressure p on the faces the regular sigma_22 at the tip is
-p(0), so T = E' I - p(0); `fracture_parameters` applies this. (The face boundary term itself vanishes for T: the
auxiliary u_2,1 is zero on theta = +-pi and the pressure has no tangential component.) A plate with free ends and
pressure sigma on the faces then gives the same T as remote tension sigma with free faces, which the tests check.
`FractureResult.biaxiality(a)` returns T sqrt(pi a) / K_I.

LIMITS TO KNOW. The result depends weakly on the ring radii when the mesh is fine; the ring-to-ring spread
(`fracture_rings`) is the practical error indicator. The domain must not touch the outer boundary, another crack
tip, or a load application, and must not contain a crack-face load unless `face_pressure` is given.

CURVED CRACKS. The straight-crack auxiliary fields are used with the local tip tangent. On a curved crack the
auxiliary field is not traction free on the faces and the J integrand has a face term -integral q W n_1 ds that the
domain form omits; both are O(|kappa| r_outer). Measured (parabolic slit in a 2 x 6 plate, 80 x 240 elements, the
domain J against the energy release rate from the compliance change under fixed load): J within 0.15 % for
|kappa| r_outer up to 0.14 and within 0.7 to 1.0 % at 0.16 to 0.24; K_II changes by 4 % between rings at
|kappa| r_outer = 0.16 and 0.24. Gosz, Dolbow and Moran report for curved interface cracks that the neglected residual terms are not
singular enough to matter at the tip (as cited in a search result; the paper was not read). The curvature correction terms were not implemented because these errors are small;
`fracture_parameters` warns when |kappa| r_outer exceeds `max_curvature_ratio` (default 0.15).

CRACK DIRECTION. `crack_direction` (and `FractureResult.kink`) turn K_I and K_II into a kink angle by the maximum
hoop stress criterion or the maximum energy release rate criterion (items 226).

References (methods in this module are adopted from):
  - F. Erdogan, G. C. Sih (1963), "On the crack extension in plates under plane loading and transverse shear", Journal of Basic Engineering 85
  - M. A. Hussain, S. L. Pinkus, S. Rubinstein (1974), "Strain energy release rate for a crack under combined mode I and mode II", ASTM STP 560
  - F. Z. Li, C. F. Shih, A. Needleman (1985), "A comparison of methods for calculating energy release rates", Engineering Fracture Mechanics 21(2)
  - C. F. Shih, B. Moran, T. Nakamura (1986), "Energy release rate along a three-dimensional crack front in a thermally stressed body", International Journal of Fracture 30
  - M. Kfouri (1986), "Some evaluations of the elastic T-term using Eshelby's method", International Journal of Fracture 30
  - M. Ayatollahi, M. Pavier, D. Smith (1998), "Determination of T-stress from finite element analysis for mode I and mixed mode I/II loading", International Journal of Fracture 91
  - J. R. Rice (1968), "A path independent integral and the approximate analysis of strain concentration by notches and cracks", Journal of Applied Mechanics 35(2)
  - T. L. Anderson (2017), "Fracture Mechanics: Fundamentals and Applications", 4th ed., CRC Press
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass

import warnings

import numpy as np

_GAUSS_2 = (np.array([-1.0, 1.0]) / np.sqrt(3.0), np.array([1.0, 1.0]))
_TRI_PTS = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])      # area coordinates (xi, eta); weights 1/6 each


@dataclass
class FractureResult:
    """Fracture parameters from one ring pair. J, K_I and K_II are per unit thickness and in the units of the model."""
    J: float
    K_I: float
    K_II: float
    J_from_K: float          # (K_I^2 + K_II^2) / E', a consistency check on J
    r_inner: float
    r_outer: float
    n_elements: int          # elements in the integration domain
    T: float = float("nan")  # T-stress (stress parallel to the crack at the tip), from the interaction integral
    curvature_ratio: float = float("nan")   # |kappa| r_outer when the crack geometry was measured (angle="auto")

    def kink(self, criterion="mts"):
        """Predicted kink angle and equivalent K for this result's K_I and K_II (see `crack_direction`)."""
        return crack_direction(self.K_I, self.K_II, criterion)

    def biaxiality(self, a):
        """Biaxiality ratio beta = T sqrt(pi a) / K_I for a crack length (or half-length) `a`."""
        return self.T * np.sqrt(np.pi * a) / self.K_I

    @property
    def consistency(self):
        """Relative difference between J (domain integral) and J_from_K."""
        return abs(self.J - self.J_from_K) / max(abs(self.J), 1e-300)


def _elastic_constants(E, nu, plane_strain):
    if plane_strain:
        Ep, kappa = E / (1.0 - nu ** 2), 3.0 - 4.0 * nu
        D = E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])
    else:
        Ep, kappa = E, (3.0 - nu) / (1.0 + nu)
        D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    return Ep, kappa, D, E / (2.0 * (1.0 + nu))


def _aux_fields(r, theta, kappa, mu):
    """Unit-K Williams fields (mode I, mode II) at polar points (r, theta) in the crack frame.

    Returns [mode I, mode II]; each entry is (sigma, du_dx1) with sigma (n, 3) = (s11, s22, s12) and
    du_dx1 (n, 2) = (u1,1, u2,1), the only displacement derivatives the interaction integral needs."""
    c2, s2 = np.cos(theta / 2), np.sin(theta / 2)
    c3, s3 = np.cos(1.5 * theta), np.sin(1.5 * theta)
    ct, st, c5 = np.cos(theta), np.sin(theta), np.cos(2.5 * theta)
    f = 1.0 / np.sqrt(2.0 * np.pi * r)
    sig1 = np.stack([f * c2 * (1 - s2 * s3), f * c2 * (1 + s2 * s3), f * s2 * c2 * c3], axis=1)
    sig2 = np.stack([-f * s2 * (2 + c2 * c3), f * s2 * c2 * c3, f * c2 * (1 - s2 * s3)], axis=1)
    g = f / (2.0 * mu)
    du1 = np.stack([g * (kappa * c2 / 2 - 3 * c2 / 4 + c5 / 4),
                    g * ((kappa - ct) * s2 * ct / 2 - (kappa - 3 * ct + 2) * st * c2 / 2)], axis=1)
    du2 = np.stack([g * (-(kappa + 3 * ct) * st * c2 / 2 + (kappa + ct + 2) * s2 * ct / 2),
                    g * (-(kappa + 3 * ct) * s2 * st / 2 - (kappa + ct - 2) * c2 * ct / 2)], axis=1)
    return [(sig1, du1), (sig2, du2)]


def _aux_T_fields(r, theta, nu_eff, Ep):
    """Auxiliary field of a unit point force f = 1 along the crack direction at the tip of a semi-infinite crack
    (Flamant-type radial field, traction free on the faces). Returns (sigma (n, 3), du_dx1 (n, 2)).
    nu_eff is nu for plane stress and nu / (1 - nu) for plane strain; Ep as in `_elastic_constants`.
    Derived symbolically; the displacement is compatible, the radial, hoop and shear strains were checked to vanish
    in their residuals. With f = 1 the interaction integral of a field with T equals T / Ep, so T = Ep * I."""
    c, s_ = np.cos(theta), np.sin(theta)
    f = 1.0 / (np.pi * r)
    sig = np.stack([-f * c ** 3, -f * c * s_ ** 2, -f * c ** 2 * s_], axis=1)
    du = np.stack([f / Ep * (nu_eff * s_ ** 2 - c ** 2) * c, f / Ep * (s_ ** 2 - nu_eff * c ** 2) * s_], axis=1)
    return sig, du


_QUAD_EDGES = {4: [(0, 1), (1, 2), (2, 3), (3, 0)], 8: [(0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7)]}
_TRI_EDGES = {3: [(0, 1), (1, 2), (2, 0)], 6: [(0, 1, 3), (1, 2, 4), (2, 0, 5)]}
# six-point rule of degree 4 on the reference triangle (Strang and Fix), weights sum to 1/2
_A1, _A2 = 0.091576213509771, 0.445948490915965
_TRI6_PTS = [(_A1, _A1, 0.109951743655322 / 2), (1 - 2 * _A1, _A1, 0.109951743655322 / 2),
             (_A1, 1 - 2 * _A1, 0.109951743655322 / 2), (_A2, _A2, 0.223381589678011 / 2),
             (1 - 2 * _A2, _A2, 0.223381589678011 / 2), (_A2, 1 - 2 * _A2, 0.223381589678011 / 2)]


def _quad8_shape(xi, eta):
    """Serendipity 8-node shape functions and natural derivatives (corner nodes 0-3, mid-edge nodes 4-7, the
    ordering of `Quad8PlaneStress`)."""
    xs = np.array([-1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0])
    es = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0])
    N, dxi, deta = np.zeros(8), np.zeros(8), np.zeros(8)
    for i in range(8):
        xii, etai = xs[i], es[i]
        if xii != 0.0 and etai != 0.0:
            a, b = xi * xii, eta * etai
            N[i] = 0.25 * (1 + a) * (1 + b) * (a + b - 1)
            dxi[i] = 0.25 * xii * (1 + b) * (2 * a + b)
            deta[i] = 0.25 * etai * (1 + a) * (a + 2 * b)
        elif xii == 0.0:
            N[i] = 0.5 * (1 - xi ** 2) * (1 + eta * etai)
            dxi[i] = -xi * (1 + eta * etai)
            deta[i] = 0.5 * (1 - xi ** 2) * etai
        else:
            N[i] = 0.5 * (1 + xi * xii) * (1 - eta ** 2)
            dxi[i] = 0.5 * xii * (1 - eta ** 2)
            deta[i] = -eta * (1 + xi * xii)
    return N, np.vstack([dxi, deta])


def _tri6_shape(xi, eta):
    """Quadratic triangle shape functions: corners 0-2, mid-edge nodes 3 (0-1), 4 (1-2), 5 (2-0)."""
    L = np.array([1 - xi - eta, xi, eta])
    dL = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    N = np.zeros(6)
    dN = np.zeros((2, 6))
    for i in range(3):
        N[i] = L[i] * (2 * L[i] - 1)
        dN[:, i] = (4 * L[i] - 1) * dL[:, i]
    for k, (a, b) in enumerate([(0, 1), (1, 2), (2, 0)]):
        N[3 + k] = 4 * L[a] * L[b]
        dN[:, 3 + k] = 4 * (dL[:, a] * L[b] + L[a] * dL[:, b])
    return N, dN


def _shape_at(nn, xi, eta):
    """Shape functions and natural derivatives of the supported plane elements at (xi, eta)."""
    if nn == 4:
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dnat = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                                [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        return N, dnat
    if nn == 8:
        return _quad8_shape(xi, eta)
    if nn == 3:
        return np.array([1 - xi - eta, xi, eta]), np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    if nn == 6:
        return _tri6_shape(xi, eta)
    raise ValueError("only Quad4, Quad8, Tri3 and Tri6 elements are supported")


def _default_points(nn):
    if nn == 4:
        return [(a, b, wa * wb) for a, wa in zip(*_GAUSS_2) for b, wb in zip(*_GAUSS_2)]
    if nn == 8:
        g3, w3 = np.polynomial.legendre.leggauss(3)
        return [(a, b, wa * wb) for a, wa in zip(g3, w3) for b, wb in zip(g3, w3)]
    if nn == 3:
        return [(p[0], p[1], 1.0 / 6.0) for p in _TRI_PTS]
    if nn == 6:
        return list(_TRI6_PTS)
    raise ValueError("only Quad4, Quad8, Tri3 and Tri6 elements are supported")


def _graded_quad_points(corner_xi, corner_eta, depth=7, order=3):
    """Quadrature on [-1, 1]^2 graded towards the corner (corner_xi, corner_eta): the cell containing the corner is
    halved `depth` times and every other cell gets an order x order Gauss rule. Integrates r^(-1/2)-type integrands
    at the corner to high accuracy."""
    g, w = np.polynomial.legendre.leggauss(order)
    pts = []
    x0, x1, y0, y1 = -1.0, 1.0, -1.0, 1.0
    for _ in range(depth):
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        cells = [(x0, xm, y0, ym), (xm, x1, y0, ym), (x0, xm, ym, y1), (xm, x1, ym, y1)]
        keep = None
        for c in cells:
            holds = (c[0] - 1e-12 <= corner_xi <= c[1] + 1e-12) and (c[2] - 1e-12 <= corner_eta <= c[3] + 1e-12)
            if holds and keep is None:
                keep = c
            else:
                pts += _cell_points(c, g, w)
        x0, x1, y0, y1 = keep
    pts += _cell_points((x0, x1, y0, y1), g, w)
    return pts


def _cell_points(c, g, w):
    hx, hy = 0.5 * (c[1] - c[0]), 0.5 * (c[3] - c[2])
    return [(0.5 * (c[0] + c[1]) + hx * a, 0.5 * (c[2] + c[3]) + hy * b, hx * hy * wa * wb)
            for a, wa in zip(g, w) for b, wb in zip(g, w)]


def _duffy_tri_points(vertex, order=6):
    """Quadrature on the reference triangle collapsed onto the corner `vertex` (0, 1 or 2): barycentric
    lambda_vertex = 1 - u, the other two u (1 - v) and u v, Jacobian u. Integrates r^(-1/2) at the vertex."""
    g, w = np.polynomial.legendre.leggauss(order)
    g, w = 0.5 * (g + 1), 0.5 * w
    others = [k for k in range(3) if k != vertex]
    pts = []
    for u, wu in zip(g, w):
        for v, wv in zip(g, w):
            lam = [0.0, 0.0, 0.0]
            lam[vertex], lam[others[0]], lam[others[1]] = 1 - u, u * (1 - v), u * v
            pts.append((lam[1], lam[2], u * wu * wv))
    return pts


def _gauss_points(coords, tip=None):
    """Isoparametric points of a Quad4, Quad8, Tri3 or Tri6: (shape derivatives dN/dx (n_pt, 2, nn),
    N (n_pt, nn), weights*detJ (n_pt,), physical points (n_pt, 2)). With `tip` given and a corner node of the element
    sitting at the tip, the rule is graded (quadrilaterals) or collapsed (triangles) towards that corner, for the
    volume integrals whose integrand is singular there; otherwise the element's standard rule is used."""
    nn = len(coords)
    pts = _default_points(nn)
    if tip is not None:
        corner = int(np.argmin(np.linalg.norm(coords[:4 if nn in (4, 8) else 3] - tip, axis=1)))
        ncorner = 4 if nn in (4, 8) else 3
        if np.linalg.norm(coords[corner] - tip) <= 1e-9 * np.ptp(coords, axis=0).max():
            if nn in (4, 8):
                cxi = np.array([-1.0, 1.0, 1.0, -1.0])[corner]
                ceta = np.array([-1.0, -1.0, 1.0, 1.0])[corner]
                pts = _graded_quad_points(cxi, ceta)
            else:
                pts = _duffy_tri_points(corner)
        elif nn in (3, 6):
            pts = list(_TRI6_PTS)                               # degree-4 rule also for Tri3 in the volume terms
        del ncorner
    out_dN, out_N, out_w, out_x = [], [], [], []
    for xi, eta, w in pts:
        N, dnat = _shape_at(nn, xi, eta)
        J = dnat @ coords
        detJ = np.linalg.det(J)
        if detJ <= 0:
            raise ValueError("element with non-positive Jacobian (check node order: counter-clockwise)")
        out_dN.append(np.linalg.solve(J, dnat))
        out_N.append(N)
        out_w.append(w * detJ)
        out_x.append(N @ coords)
    return np.array(out_dN), np.array(out_N), np.array(out_w), np.array(out_x)


def to_quadratic_mesh(nodes, elements):
    """Add mid-edge nodes to a Quad4 or Tri3 mesh: returns (nodes, elements) of Quad8 or Tri6 elements. Edges are
    keyed by their end nodes, so a slit stays open (the two faces keep distinct nodes and distinct mid nodes)."""
    nodes = np.asarray(nodes, float)
    elements = np.asarray(elements, dtype=int)
    local = _QUAD_EDGES[4] if elements.shape[1] == 4 else _TRI_EDGES[3]
    new_nodes, mid, out = [nodes], {}, []
    count = len(nodes)
    for el in elements:
        row = list(el)
        for a, b in local:
            key = (min(el[a], el[b]), max(el[a], el[b]))
            if key not in mid:
                mid[key] = count
                new_nodes.append(0.5 * (nodes[el[a]] + nodes[el[b]])[None, :])
                count += 1
            row.append(mid[key])
        out.append(row)
    return np.vstack(new_nodes), np.array(out, dtype=int)


def _boundary_edges(elements):
    """Free edges (belonging to exactly one element): (n, 2) corner pairs for linear elements, (n, 3) = (a, b, mid)
    for quadratic ones."""
    elements = np.asarray(elements, dtype=int)
    nn = elements.shape[1]
    local = (_QUAD_EDGES if nn in (4, 8) else _TRI_EDGES)[nn]
    count, store = {}, {}
    for el in elements:
        for edge in local:
            a, b = el[edge[0]], el[edge[1]]
            key = (min(a, b), max(a, b))
            count[key] = count.get(key, 0) + 1
            store[key] = [a, b] + ([el[edge[2]]] if len(edge) == 3 else [])
    rows = [store[k] for k, v in count.items() if v == 1]
    return np.array(rows, dtype=int).reshape(-1, 3 if nn in (6, 8) else 2)


def crack_face_edges(nodes, elements, tip, angle=0.0, tol=None):
    """Element edges lying on the (straight) crack faces behind the tip.

    An edge qualifies if it is a free boundary edge and both its end nodes lie on the crack line through `tip` with
    direction `angle`, behind the tip. Returns (edges, side): edges is (m, 2) for linear elements and (m, 3) =
    (a, b, mid) for quadratic ones; side = +1 when the body lies on the local +x2 side of the edge (upper face,
    polar angle +pi), -1 for the lower face."""
    nodes = np.asarray(nodes, float)
    tip = np.asarray(tip, float)
    ca, sa = np.cos(angle), np.sin(angle)
    scale = float(np.ptp(nodes, axis=0).max())
    tol = 1e-9 * scale if tol is None else tol
    d = nodes - tip
    x1, x2 = d @ [ca, sa], d @ [-sa, ca]
    edges = _boundary_edges(elements)
    elements = np.asarray(elements, dtype=int)
    keep, side = [], []
    for row in edges:
        a, b = row[0], row[1]
        if abs(x2[a]) <= tol and abs(x2[b]) <= tol and x1[a] <= tol and x1[b] <= tol and abs(x1[a] - x1[b]) > tol:
            if len(row) == 3 and abs(x1[row[2]] - 0.5 * (x1[a] + x1[b])) > 1e-6 * abs(x1[a] - x1[b]):
                raise ValueError("crack-face edge with a mid node away from the middle (quarter-point or curved) "
                                 "is not supported")
            owner = elements[(elements == a).any(axis=1) & (elements == b).any(axis=1)][0]
            keep.append(row)
            side.append(1.0 if (x2[owner].mean() > 0) else -1.0)
    return np.array(keep, dtype=int).reshape(-1, edges.shape[1]), np.array(side)


def _face_pressure_value(pressure, x1):
    return pressure(x1) if callable(pressure) else pressure * np.ones_like(x1)


def _edge_shape(n_nodes, xi):
    """Shape functions and d/dxi on the edge (xi = -1 at node a, +1 at node b, mid node last)."""
    if n_nodes == 2:
        return np.array([(1 - xi) / 2, (1 + xi) / 2]), np.array([-0.5, 0.5])
    return (np.array([xi * (xi - 1) / 2, xi * (xi + 1) / 2, 1 - xi ** 2]),
            np.array([xi - 0.5, xi + 0.5, -2 * xi]))


def crack_face_pressure_load(nodes, elements, tip, pressure, angle=0.0, tol=None):
    """Consistent nodal force vector (2 n_nodes) for a pressure that opens the crack faces behind `tip`.

    `pressure` is a number or a callable of the local coordinate x1 (<= 0 behind the tip). Use it as the load of the
    solve whose result is passed to `fracture_parameters(..., face_pressure=...)`. Works for linear and quadratic
    elements (the mid node of a quadratic edge takes its consistent share)."""
    nodes = np.asarray(nodes, float)
    tip = np.asarray(tip, float)
    ca, sa = np.cos(angle), np.sin(angle)
    edges, side = crack_face_edges(nodes, elements, tip, angle, tol)
    f = np.zeros(2 * len(nodes))
    e2 = np.array([-sa, ca])
    gp, gw = np.polynomial.legendre.leggauss(4)
    for row, sd in zip(edges, side):
        a, b = row[0], row[1]
        length = np.linalg.norm(nodes[b] - nodes[a])
        for g, w in zip(gp, gw):
            N, _ = _edge_shape(len(row), g)
            x1 = float((N[0] * (nodes[a] - tip) + N[1] * (nodes[b] - tip) + (N[2] * (nodes[row[2]] - tip) if len(row) == 3 else 0.0)) @ [ca, sa])
            p = float(_face_pressure_value(pressure, np.array([x1]))[0])
            force = p * sd * e2 * (w * length / 2.0)           # traction on the body: +p e2 on the upper face
            for k, node in enumerate(row):
                f[2 * node:2 * node + 2] += N[k] * force
    return f


def _face_terms(nodes, elements, Uxy, tip, angle, q, R, kappa, mu, pressure, tol=None):
    """Boundary terms (J_face, I_face_mode_I, I_face_mode_II) for a pressure on straight crack faces.

    The displacement is polynomial along an edge (linear or quadratic), so the J term needs only a low-order rule.
    The auxiliary term behaves like r^(-1/2) at the tip: on the edge that touches the tip it is integrated after the
    substitution r = r_far tau^2, which removes the singularity; other edges use 8 Gauss points."""
    edges, side = crack_face_edges(nodes, elements, tip, angle, tol)
    J_f, I1_f, I2_f = 0.0, 0.0, 0.0
    gp, gw = np.polynomial.legendre.leggauss(8)
    scale = float(np.ptp(nodes, axis=0).max())
    for row, sd in zip(edges, side):
        a, b = row[0], row[1]
        if all(q[k] <= 0 for k in row):
            continue
        xa, xb = (nodes[a] - tip) @ R[:, 0], (nodes[b] - tip) @ R[:, 0]
        ul = np.array([R.T @ Uxy[k] for k in row])             # local displacements of the edge nodes
        ql = np.array([q[k] for k in row])
        t2 = sd                                                 # t = -p n_out = (0, p * side)
        at_tip = min(abs(xa), abs(xb)) <= 1e-9 * scale
        for g, w in zip(gp, gw):
            tau = 0.5 * (1 + g)                                 # in (0, 1)
            if at_tip:
                far_is_a = abs(xa) > abs(xb)
                x_far = xa if far_is_a else xb
                x1 = x_far * tau ** 2                           # r = r_far tau^2, tip at tau = 0
                dx = abs(x_far) * 2.0 * tau * 0.5 * w
            else:
                x1 = (1 - tau) * xa + tau * xb
                dx = abs(xb - xa) * 0.5 * w
            xi = (2.0 * x1 - (xa + xb)) / (xb - xa)             # affine edge: xi = -1 at a, +1 at b
            N, dN = _edge_shape(len(row), xi)
            qg = float(N @ ql)
            du1 = (dN @ ul) / ((xb - xa) / 2.0)                 # (u1,1, u2,1) along the face
            p = float(_face_pressure_value(pressure, np.array([x1]))[0])
            J_f += dx * qg * p * t2 * du1[1]
            aux = _aux_fields(np.array([max(-x1, 1e-300)]), np.array([sd * np.pi]), kappa, mu)
            I1_f += dx * qg * p * t2 * aux[0][1][0, 1]
            I2_f += dx * qg * p * t2 * aux[1][1][0, 1]
    return J_f, I1_f, I2_f


def _rotate_voigt(v, R):
    """Rotate an in-plane engineering-Voigt strain (e11, e22, gamma12) from global to local axes (columns of R)."""
    t = np.array([[v[0], v[2] / 2.0], [v[2] / 2.0, v[1]]])
    tl = R.T @ t @ R
    return np.array([tl[0, 0], tl[1, 1], 2.0 * tl[0, 1]])


def thermal_initial_strain(alpha, dT, nu=0.0, plane_strain=False):
    """Nodal in-plane thermal strain (n, 3) for a temperature change `dT` (array, one value per node) and expansion
    coefficient `alpha`: alpha dT (1 + nu) in plane strain (out-of-plane strain held at zero), alpha dT in plane
    stress, no shear."""
    dT = np.asarray(dT, float)
    e = alpha * dT * ((1.0 + nu) if plane_strain else 1.0)
    return np.column_stack([e, e, np.zeros_like(e)])


def _volume_terms(nodes, elements, Uxy, q, R, D, kappa, mu, Ep, nu_eff, tip, initial_strain, body_force):
    """Volume terms of the domain integrals for an initial strain and a body force (Shih, Moran and Nakamura 1986):
    J += integral q [ -b_i u_i,1 + sigma_ij eps0_ij,1 ] dA and the same with the auxiliary field for I(1,2):
    integral q [ -b_i u^aux_i,1 + sigma^aux_ij eps0_ij,1 ] dA. They run over the whole support of q (the elements
    inside the inner ring included), because q = 1 there. Returns (J_v, I1_v, I2_v, IT_v)."""
    out = np.zeros(4)
    ca, sa = R[0, 0], R[1, 0]
    support = np.flatnonzero((q[elements] > 0).any(axis=1))
    for e in support:
        coords, u = nodes[elements[e]], Uxy[elements[e]]
        dN, N, w, x = _gauss_points(coords, tip=tip)
        qe = q[elements[e]]
        eps0_e = None if initial_strain is None else initial_strain[elements[e]]
        b_e = None if body_force is None else body_force[elements[e]]
        for g in range(len(w)):
            qg = float(N[g] @ qe)
            if qg <= 0.0:
                continue
            grad_u_l = R.T @ (u.T @ dN[g].T) @ R
            eps = np.array([grad_u_l[0, 0], grad_u_l[1, 1], grad_u_l[0, 1] + grad_u_l[1, 0]])
            d1 = ca * dN[g][0] + sa * dN[g][1]                  # d/dx1 (local) of the shape functions
            deps0 = np.zeros(3)
            b_l = np.zeros(2)
            if eps0_e is not None:
                eps = eps - _rotate_voigt(N[g] @ eps0_e, R)
                deps0 = _rotate_voigt(d1 @ eps0_e, R)
            if b_e is not None:
                b_l = R.T @ (N[g] @ b_e)
            sig_v = D @ eps
            out[0] += qg * (-float(b_l @ grad_u_l[:, 0]) + float(sig_v @ deps0)) * w[g]
            d_l = R.T @ (x[g] - tip)
            r, th = np.hypot(*d_l), np.arctan2(d_l[1], d_l[0])
            aux = _aux_fields(np.array([r]), np.array([th]), kappa, mu)
            aux = aux + [_aux_T_fields(np.array([r]), np.array([th]), nu_eff, Ep)]
            for mode, (sa_v, du1) in enumerate(aux):
                out[1 + mode] += qg * (-float(b_l @ du1[0]) + float(sa_v[0] @ deps0)) * w[g]
    return out


@dataclass
class TipGeometry:
    """Local crack geometry at a tip: `angle` (radians, direction ahead of the tip), signed `curvature`
    (1 / length; positive when the crack bends counter-clockwise going towards the tip) and the number of face
    points used."""
    angle: float
    curvature: float
    n_points: int


def crack_tip_geometry(nodes, elements, tip, radius, angle0=None):
    """Tangent direction and curvature of the crack at `tip` from the free (crack-face) edges within `radius`.

    The free element edges whose nodes all lie within `radius` of the tip are the crack faces (the domain must not
    reach the plate boundary). A parabola y' = a x'^2 + b x' through the tip is fitted in a frame that is rotated
    until b vanishes; the angle is the tangent ahead of the tip and the curvature is 2a / (1 + b^2)^(3/2).
    `angle0` is an optional starting direction; by default the direction away from the mean of the face points."""
    nodes = np.asarray(nodes, float)
    tip = np.asarray(tip, float)
    edges = _boundary_edges(elements)
    dist = np.linalg.norm(nodes - tip, axis=1)
    pts = sorted({int(k) for row in edges if all(dist[j] <= radius for j in row) for k in row})
    pts = [k for k in pts if dist[k] > 1e-12 * max(radius, 1e-300)]
    if len(pts) < 3:
        raise ValueError("fewer than 3 crack-face nodes within the radius: increase it or check the mesh")
    rel = nodes[pts] - tip
    if angle0 is None:
        back = rel.mean(axis=0)
        angle0 = float(np.arctan2(-back[1], -back[0]))
    ang = angle0
    a = 0.0
    for _ in range(6):
        ca, sa = np.cos(ang), np.sin(ang)
        x = rel @ [ca, sa]
        y = rel @ [-sa, ca]
        A = np.column_stack([x ** 2, x])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        ang += float(np.arctan(b))
    b = 0.0
    curvature = float(2.0 * a / (1.0 + b ** 2) ** 1.5)
    return TipGeometry(angle=float(ang), curvature=curvature, n_points=len(pts))


def fracture_parameters(nodes, elements, U, tip, *, E, nu, angle=0.0, plane_strain=False,
                        r_inner, r_outer, face_pressure=None, max_curvature_ratio=0.15,
                        initial_strain=None, body_force=None):
    """J, K_I and K_II for one ring pair by the domain and interaction integrals.

    Parameters
    ----------
    nodes : (n_nodes, 2) coordinates. The crack is a slit: nodes on its two faces are distinct.
    elements : (n_elem, 3 or 4) connectivity, counter-clockwise (Tri3, Tri6, Quad4 or Quad8; one type per call; mid-edge nodes last, as in the package's own elements).
    U : (2 n_nodes,) displacements ordered (ux, uy) per node.
    tip : (2,) crack-tip coordinates. angle : crack direction at the tip (radians from +x, pointing AHEAD of the tip),
        or "auto" to measure it (and the curvature) from the crack-face edges within r_outer (`crack_tip_geometry`).
        Curved cracks are handled by using the tip tangent with straight-crack auxiliary fields; the error grows with
        the curvature ratio |kappa| r_outer (see the module notes) and a warning is issued above `max_curvature_ratio`.
    E, nu, plane_strain : isotropic elastic constants and the plane condition used in the solve.
    r_inner, r_outer : q = 1 for r <= r_inner, linear to 0 at r_outer (distance from the tip, nodal q).
    face_pressure : None (traction-free faces), a number, or a callable of the local x1 (<= 0 behind the tip): the
        pressure that opens the crack faces in the solve that produced U (see `crack_face_pressure_load`). The faces
        must be straight within the domain (item 239 supports no other face loading).
    initial_strain : None or (n_nodes, 3) nodal initial (thermal) strain (e11, e22, gamma12) in the plane condition of
        the solve (for a temperature change dT use `thermal_initial_strain`); U is the total displacement and the
        stress is D (eps - eps0). Adds the Shih-Moran-Nakamura volume terms.
    body_force : None or (n_nodes, 2) nodal body force per unit area (global components) that the solve was loaded
        with (equilibrium: div sigma + b = 0). Adds the corresponding volume terms. No inertia terms.
    """
    nodes = np.asarray(nodes, float)
    elements = np.asarray(elements, dtype=int)
    U = np.asarray(U, float).ravel()
    tip = np.asarray(tip, float)
    if not 0 < r_inner < r_outer:
        raise ValueError("need 0 < r_inner < r_outer")
    initial_strain = None if initial_strain is None else np.asarray(initial_strain, float)
    body_force = None if body_force is None else np.asarray(body_force, float)
    if initial_strain is not None and initial_strain.shape != (len(nodes), 3):
        raise ValueError("initial_strain must have shape (n_nodes, 3)")
    if body_force is not None and body_force.shape != (len(nodes), 2):
        raise ValueError("body_force must have shape (n_nodes, 2)")
    Ep, kappa, D, mu = _elastic_constants(E, nu, plane_strain)
    curvature_ratio = float("nan")
    if isinstance(angle, str):
        if angle != "auto":
            raise ValueError("angle must be a number or 'auto'")
        geo = crack_tip_geometry(nodes, elements, tip, r_outer)
        angle, curvature_ratio = geo.angle, abs(geo.curvature) * r_outer
        if curvature_ratio > max_curvature_ratio:
            import warnings
            warnings.warn(f"crack curvature ratio |kappa| r_outer = {curvature_ratio:.3f} exceeds {max_curvature_ratio}: "
                          "K_II and the ring independence degrade for strongly curved cracks; use a smaller r_outer",
                          RuntimeWarning, stacklevel=2)
    ca, sa = np.cos(angle), np.sin(angle)
    R = np.array([[ca, -sa], [sa, ca]])                       # columns: local e1, e2 in global coordinates
    dist = np.linalg.norm(nodes - tip, axis=1)
    q = np.clip((r_outer - dist) / (r_outer - r_inner), 0.0, 1.0)
    in_domain = (q[elements] > 0).any(axis=1) & (q[elements] < 1).any(axis=1)
    Uxy = U.reshape(-1, 2)
    nu_eff = nu / (1.0 - nu) if plane_strain else nu
    J_dom, I_1, I_2, I_T, n_used = 0.0, 0.0, 0.0, 0.0, 0
    for e in np.flatnonzero(in_domain):
        coords, u = nodes[elements[e]], Uxy[elements[e]]
        dN, N, w, x = _gauss_points(coords)
        qe = q[elements[e]]
        eps0_e = None if initial_strain is None else initial_strain[elements[e]]
        for g in range(len(w)):
            grad_u = u.T @ dN[g].T                              # (2, 2): d u_i / d x_j in global axes
            gq = dN[g] @ qe                                     # global grad q
            grad_u_l = R.T @ grad_u @ R                         # local axes
            gq_l = R.T @ gq
            eps = np.array([grad_u_l[0, 0], grad_u_l[1, 1], grad_u_l[0, 1] + grad_u_l[1, 0]])
            if eps0_e is not None:                              # stress and W use the mechanical strain
                eps = eps - _rotate_voigt(N[g] @ eps0_e, R)
            sig_v = D @ eps
            sig = np.array([[sig_v[0], sig_v[2]], [sig_v[2], sig_v[1]]])
            W = 0.5 * float(sig_v @ eps)
            # J
            term = sig.T @ grad_u_l[:, 0]                       # sigma_ij u_i,1 -> index j
            term = term - np.array([W, 0.0])
            J_dom += float(term @ gq_l) * w[g]
            # interaction integral for the two unit auxiliary modes
            d = x[g] - tip
            d_l = R.T @ d
            r, th = np.hypot(*d_l), np.arctan2(d_l[1], d_l[0])
            if r < 1e-12 * max(r_outer, 1.0):
                raise ValueError("a Gauss point coincides with the tip inside the domain; increase r_inner")
            aux = _aux_fields(np.array([r]), np.array([th]), kappa, mu)
            sT, duT = _aux_T_fields(np.array([r]), np.array([th]), nu_eff, Ep)
            aux = aux + [(sT, duT)]
            for mode, (sa_v, du1) in enumerate(aux):
                sa_v, du1 = sa_v[0], du1[0]
                sig_aux = np.array([[sa_v[0], sa_v[2]], [sa_v[2], sa_v[1]]])
                # aux strain from aux stress through the compliance of the same plane condition
                eps_aux = np.linalg.solve(D, sa_v)
                W12 = float(sig_v @ eps_aux)                     # sigma_ij eps^aux_ij (Voigt: engineering shear)
                part = sig.T @ du1 + sig_aux.T @ grad_u_l[:, 0] - np.array([W12, 0.0])
                val = float(part @ gq_l) * w[g]
                if mode == 0:
                    I_1 += val
                elif mode == 1:
                    I_2 += val
                else:
                    I_T += val
        n_used += 1
    if initial_strain is not None or body_force is not None:
        initial_strain = None if initial_strain is None else np.asarray(initial_strain, float)
        body_force = None if body_force is None else np.asarray(body_force, float)
        Jv, I1v, I2v, ITv = _volume_terms(nodes, elements, Uxy, q, R, D, kappa, mu, Ep, nu_eff, tip,
                                          initial_strain, body_force)
        J_dom, I_1, I_2, I_T = J_dom + Jv, I_1 + I1v, I_2 + I2v, I_T + ITv
    if face_pressure is not None:
        J_f, I1_f, I2_f = _face_terms(nodes, elements, Uxy, tip, angle, q, R, kappa, mu, face_pressure)
        J_dom, I_1, I_2 = J_dom - J_f, I_1 - I1_f, I_2 - I2_f
    T_corr = 0.0
    if face_pressure is not None:
        T_corr = float(_face_pressure_value(face_pressure, np.array([0.0]))[0])    # regular sigma_22 at the tip is -p(0)
    K_I, K_II = Ep * I_1 / 2.0, Ep * I_2 / 2.0
    return FractureResult(J=float(J_dom), K_I=float(K_I), K_II=float(K_II),
                          J_from_K=float((K_I ** 2 + K_II ** 2) / Ep),
                          r_inner=float(r_inner), r_outer=float(r_outer), n_elements=int(n_used),
                          T=float(Ep * I_T - T_corr), curvature_ratio=float(curvature_ratio))


@dataclass
class PlasticJResult:
    """Result of `j_integral_plastic`.  J per unit thickness, in the units of the model."""
    J: float                   # mean over the rings
    rings: tuple               # J of each (r_inner, r_outer)
    spread: float              # (largest - smallest) / mean: the indicator of error
    plastic_radius: float      # farthest point from the tip that has yielded; 0 if none


def j_integral_plastic(structure, tip, radii, angle=0.0, thickness=1.0, half=False, max_spread=0.05):
    """J integral of a crack in a plastic (``viscoplasticity.ViscoplasticStructure``) plane model, from its last load step.

    The domain integral of `fracture_parameters` with the total work density: elastic energy plus the work of the plastic strain,
    ``W = stress : elastic strain / 2 + integral of the yield stress over p``.  This treats the material as if it were nonlinear elastic
    (deformation theory).  It holds for loading that only grows and stays nearly proportional, not for unloading or a growing crack.

    ``structure``: a solved ``ViscoplasticStructure`` of Quad4, Quad8, Tri3 or Tri6 elements in plane strain or plane stress; materials
    rate independent (``K = 0``) without back-stresses, or elastic.  ``radii``: list of ``(r_inner, r_outer)``; the rings must lie inside
    the body apart from the crack faces, which must be straight and free of load.  ``angle``: direction of the crack, radians, pointing ahead.
    ``thickness``: as given to the structure.  ``half=True``: the model is one half of a part that is symmetric about the crack line.

    Warns if the rings differ by more than ``max_spread``.  Near the tip the loading is not proportional, so take rings that are large
    compared with the elements there."""
    s = structure
    materials = s.materials
    if any(getattr(m, "kinematic", ()) or getattr(m, "K", 0) or (hasattr(m, "update") and not hasattr(m, "plastic_work")) for m in materials):
        raise ValueError("only rate-independent isotropic plasticity and elastic materials are covered")
    if s.nodes.shape[1] != 2:
        raise ValueError("only plane models are covered")
    tip = np.asarray(tip, float)
    B, nc, n = s.B, s.nc, len(s.nodes)

    def gradient(field):                                   # (n_gp, 2): d field / dx, dy, from the strain operator
        u = np.zeros(2 * n)
        u[0::2] = field
        e = (B @ u).reshape(-1, nc)
        return e[:, [0, 2 if nc == 3 else 3]]

    sig = s.sig[:, [0, 1, 3]]
    strain = s.eps.copy()
    work = np.zeros(len(s.w))
    for m, i, state in zip(materials, s.at, s.state):
        if state is not None:
            strain[i] -= state[0]
            work[i] = m.plastic_work(state[1])
    work += 0.5 * np.einsum("ni,ni->n", s.sig, strain)
    e1 = np.array([np.cos(angle), np.sin(angle)])
    du1 = np.column_stack([gradient(s.u[0::2]) @ e1, gradient(s.u[1::2]) @ e1])            # d u_i / d x1
    distance = np.linalg.norm(s.nodes - tip, axis=1)
    values = []
    for r_inner, r_outer in radii:
        if not 0 < r_inner < r_outer:
            raise ValueError("need 0 < r_inner < r_outer")
        gq = gradient(np.clip((r_outer - distance) / (r_outer - r_inner), 0.0, 1.0))
        flux = np.column_stack([sig[:, 0] * gq[:, 0] + sig[:, 2] * gq[:, 1], sig[:, 2] * gq[:, 0] + sig[:, 1] * gq[:, 1]])    # sigma . grad q
        J = s.w @ (np.einsum("ni,ni->n", du1, flux) - work * (gq @ e1))
        values.append(float(J) / thickness * (2.0 if half else 1.0))
    yielded = s.p > 0
    reach = 0.0
    if yielded.any():
        ne, ng = s.shape
        shape = np.repeat(np.arange(ne), ng)[yielded]
        reach = float(np.linalg.norm(s.nodes[s.elements[np.unique(shape)]].mean(axis=1) - tip, axis=1).max())
    mean = float(np.mean(values))
    spread = float((max(values) - min(values)) / max(abs(mean), 1e-300))
    if spread > max_spread:
        warnings.warn(f"J differs by {100 * spread:.1f}% between the rings: refine the mesh, take larger rings, or the loading is not "
                      "proportional", RuntimeWarning, stacklevel=2)
    return PlasticJResult(mean, tuple(values), spread, reach)


@dataclass
class KinkResult:
    """Predicted crack kink: `angle` in radians, counter-clockwise from the current crack direction (negative for a
    positive K_II), and `K_eq`, the equivalent stress intensity factor that is compared with the mode I toughness."""
    angle: float
    K_eq: float
    criterion: str

    @property
    def degrees(self):
        return float(np.degrees(self.angle))

    def global_direction(self, crack_angle):
        """Direction of the new crack segment in the global frame (radians), given the current crack direction."""
        return float(crack_angle + self.angle)


def _hpr_energy(theta, K_I, K_II):
    """Energy release rate (times E') of an infinitesimal straight kink at angle theta (Hussain, Pinkus and
    Rubinstein 1974), in the convention where positive K_II turns the crack to negative theta."""
    a = theta / np.pi
    c, s = np.cos(theta), np.sin(theta)
    return (4.0 / (3.0 + c ** 2) ** 2 * ((1.0 - a) / (1.0 + a)) ** a *
            ((1.0 + 3.0 * c ** 2) * K_I ** 2 - 8.0 * s * c * K_I * K_II + (9.0 - 5.0 * c ** 2) * K_II ** 2))


def crack_direction(K_I, K_II, criterion="mts"):
    """Kink angle of a growing crack from the stress intensity factors at its tip.

    criterion = "mts": maximum circumferential (hoop) stress, Erdogan and Sih 1963, closed form
        theta = 2 atan[(K_I - sqrt(K_I^2 + 8 K_II^2)) / (4 K_II)]; K_eq = max over theta of
        cos(theta/2) [K_I cos^2(theta/2) - 1.5 K_II sin(theta)].
    criterion = "gmax": maximum energy release rate of an infinitesimal kink, with the closed form of Hussain, Pinkus
        and Rubinstein 1974; K_eq = sqrt(E' G_max) (same units as K).
    "k2zero" (K_II = 0 at the new tip, Cotterell and Rice 1980) is not available: it needs the kink functions of
    Amestoy and Leblond (1992), which this module does not carry.

    Angle convention: radians, counter-clockwise from the current crack direction, so a positive K_II gives a negative
    angle. Valid for K_I > 0 (an opening crack); mode III is not included."""
    K_I, K_II = float(K_I), float(K_II)
    if criterion == "k2zero":
        raise NotImplementedError("the K_II = 0 criterion needs the Amestoy-Leblond kink functions; not implemented")
    if criterion not in ("mts", "gmax"):
        raise ValueError("criterion must be 'mts' or 'gmax'")
    if criterion == "mts":
        theta = 0.0 if K_II == 0.0 else 2.0 * np.arctan((K_I - np.sqrt(K_I ** 2 + 8.0 * K_II ** 2)) / (4.0 * K_II))
        if K_I == 0.0 and K_II != 0.0:
            theta = -np.sign(K_II) * np.arccos(1.0 / 3.0)
        K_eq = np.cos(theta / 2) * (K_I * np.cos(theta / 2) ** 2 - 1.5 * K_II * np.sin(theta))
        return KinkResult(angle=float(theta), K_eq=float(K_eq), criterion="mts")
    # gmax: a pure mode II tie between +/- angles is broken as the limit K_I -> 0+ (negative angle for K_II > 0)
    K_I_eff = K_I if K_I != 0.0 else 1e-12 * max(abs(K_II), 1e-300)
    grid = np.linspace(-0.98 * np.pi, 0.98 * np.pi, 4001)
    g = _hpr_energy(grid, K_I_eff, K_II)
    i = int(np.argmax(g))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda t: -_hpr_energy(t, K_I_eff, K_II), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-12})
    theta = float(res.x)
    return KinkResult(angle=theta, K_eq=float(np.sqrt(max(-res.fun, 0.0))), criterion="gmax")


def fracture_rings(nodes, elements, U, tip, radii, **kwargs):
    """`fracture_parameters` for several (r_inner, r_outer) pairs. Returns the list of results; the spread of K_I
    over the rings is the practical indicator of integration error (small and flat when the mesh is adequate)."""
    return [fracture_parameters(nodes, elements, U, tip, r_inner=ri, r_outer=ro, **kwargs) for ri, ro in radii]


def ring_spread(results, name="K_I"):
    """Relative range (max - min) / |mean| of a result field over a list of ring results."""
    v = np.array([getattr(r, name) for r in results], float)
    return float((v.max() - v.min()) / max(abs(v.mean()), 1e-300))


def slit_rectangle_mesh(x0, x1, y0, y1, nx, ny, crack_x, crack_y=None):
    """Quad4 mesh of the rectangle [x0, x1] x [y0, y1] with a straight horizontal crack modelled as a slit.

    crack_x = (xa, xb): the crack lies on the grid line y = crack_y (default: the middle line, ny must be even) from
    xa to xb. Nodes strictly inside the crack are duplicated (upper face keeps the original id, lower face gets a new
    id). An end that lies inside the plate is a crack tip and its node is shared; an end on the plate boundary
    (edge crack) is duplicated too. xa and xb must be grid lines. Returns (nodes, elements, tips) with tips the list
    of interior crack-tip coordinates. Elements are counter-clockwise."""
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    jc = ny // 2 if crack_y is None else int(np.argmin(np.abs(ys - crack_y)))
    if crack_y is None and ny % 2:
        raise ValueError("ny must be even for a crack on the middle line")
    tol = 1e-9 * max(x1 - x0, y1 - y0)
    xa, xb = crack_x
    for xv in (xa, xb):
        if np.min(np.abs(xs - xv)) > tol:
            raise ValueError("crack ends must lie on grid lines")

    def nid(i, j):
        return i * (ny + 1) + j

    nodes = [[xs[i], ys[j]] for i in range(nx + 1) for j in range(ny + 1)]
    dup = {}
    tips = []
    for i, xv in enumerate(xs):
        if xv < xa - tol or xv > xb + tol:
            continue
        end_a, end_b = abs(xv - xa) <= tol, abs(xv - xb) <= tol
        interior_tip = (end_a and xa > x0 + tol) or (end_b and xb < x1 - tol)
        if interior_tip:
            tips.append((xv, ys[jc]))
            continue
        dup[nid(i, jc)] = len(nodes)
        nodes.append([xv, ys[jc]])
    elements = []
    for i in range(nx):
        for j in range(ny):
            quad = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            if j == jc - 1:                                   # element below the crack line: top nodes on the lower face
                quad[2] = dup.get(quad[2], quad[2])
                quad[3] = dup.get(quad[3], quad[3])
            elements.append(quad)
    return np.array(nodes), np.array(elements, dtype=int), tips


def crack_tip_rings(nodes, elements, tip, radius, rings=6, grading=2.0):
    """Replace the elements around a crack tip by rings that get finer towards it; the rest of the mesh stays as it is.

    ``nodes, elements``: Quad4 or Tri3 mesh in which the crack is a slit (two nodes at every point of its faces), straight within
    ``radius``.  ``tip``: coordinates of the tip, which must be a node.  ``radius``: elements with a node closer to the tip are
    replaced; take one to three element sizes, and less than the distance to another tip or to the edge ahead.  ``rings``: number of rings.
    ``grading``: the radii grow with this power, 1 = equal widths.

    Around the tip lie triangles, or in a Quad4 mesh quadrilaterals with one corner at the tip that span two sectors.  Use
    `to_quadratic_mesh` afterwards for accurate K.  With elements of a quarter of the crack length outside the rings the error of K fell from
    1.4% to 0.07% for a centre crack and from 4.7% to 0.14% for an edge crack.  Call it again for a second tip.

    Returns ``(nodes, elements, kept)``.  Nodes are renumbered.  ``kept``: numbers of the old elements that are still there; they come first and in
    the old order, so properties per element are taken over with ``old[kept]``."""
    nodes, elements, tip = np.asarray(nodes, float), np.asarray(elements, int), np.asarray(tip, float)
    if elements.shape[1] not in (3, 4):
        raise ValueError("crack_tip_rings needs a Quad4 or Tri3 mesh; apply to_quadratic_mesh afterwards")
    if rings < 2 or grading < 1.0:
        raise ValueError("at least 2 rings and grading >= 1 are needed")
    dist = np.linalg.norm(nodes - tip, axis=1)
    t = int(np.argmin(dist))
    size = np.linalg.norm(np.ptp(nodes, axis=0))
    if dist[t] > 1e-9 * size:
        raise ValueError("the crack tip must be a node")
    out = (dist[elements] < radius * (1 - 1e-9)).any(axis=1)
    follow = {int(a): int(c) for a, c in _boundary_edges_directed(elements[out])}
    if t not in follow:
        raise ValueError("no free edge starts at the tip: the crack is not a slit, or this is not its tip")
    loop = [t]
    while follow[loop[-1]] != t:                                   # around the removed elements, counter-clockwise
        loop.append(follow[loop[-1]])
        if len(loop) > len(follow):
            raise ValueError("the removed elements do not form one patch around the tip; change radius")
    if len(loop) != len(follow):
        raise ValueError("the removed elements do not form one patch around the tip; change radius")
    loop = loop[1:]
    d = nodes[loop] - tip
    back = d[0] / np.linalg.norm(d[0])                             # from the tip along the crack
    on = (np.abs(d[:, 0] * back[1] - d[:, 1] * back[0]) < 1e-6 * np.linalg.norm(d, axis=1)) & (d @ back > 0)
    first = int(np.argmin(on)) - 1                                 # last node on the lower face, then on the upper one
    last = len(loop) - int(np.argmin(on[::-1]))
    if on.all() or not on[-1] or abs(np.linalg.norm(d[first]) - np.linalg.norm(d[last])) > 1e-6 * size:
        raise ValueError("the two crack faces do not match within radius, or the crack is not straight there")
    rim = np.array(loop[first:last + 1])
    d = nodes[rim] - tip
    R = np.linalg.norm(d, axis=1)
    turn = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    if np.any(np.diff(turn) <= 1e-9) or abs(turn[-1] - turn[0] - 2 * np.pi) > 1e-6:
        raise ValueError("the rim of the removed elements is not visible from the tip; change radius")
    unit, level = d / R[:, None], (np.arange(1, rings) / rings) ** grading
    r = level[:, None] * (level[:, None] * R + (1 - level[:, None]) * R.min())           # circles inside, the rim outside
    inner = (tip + r[:, :, None] * unit).reshape(-1, 2)
    grid = np.vstack([len(nodes) + np.arange(r.size).reshape(r.shape), rim])
    quads = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=-1).reshape(-1, 4)
    if elements.shape[1] == 4:
        n = len(rim) - 1                                             # even, because the patch consists of quadrilaterals
        centre = np.c_[np.full(n // 2, t), grid[0, 0:n:2], grid[0, 1:n:2], grid[0, 2:n + 1:2]]
        new = np.vstack([centre, quads])
    else:
        centre = np.c_[np.full(len(rim) - 1, t), grid[0, :-1], grid[0, 1:]]
        new = np.vstack([centre, quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    kept = np.flatnonzero(~out)
    nodes, elements = np.vstack([nodes, inner]), np.vstack([elements[kept], new])
    used = np.unique(elements)
    number = np.full(len(nodes), -1)
    number[used] = np.arange(len(used))
    return nodes[used], number[elements], kept


def _boundary_edges_directed(elements):
    """Edges of exactly one element, in the direction of that element."""
    pairs = np.vstack([np.c_[elements[:, i], np.roll(elements, -1, axis=1)[:, i]] for i in range(elements.shape[1])])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    both = {(int(a), int(c)) for a, c in pairs}
    return [(a, c) for a, c in both if (c, a) not in both]
