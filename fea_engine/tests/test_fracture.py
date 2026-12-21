# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Domain J-integral and interaction integral (roadmap item 225)."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea_engine.elements.solids import Quad4PlaneStress, Quad8PlaneStress, Tri6PlaneStress
from fea_engine.fracture import (_aux_fields, _elastic_constants, crack_face_edges, crack_face_pressure_load,
                                 fracture_parameters, fracture_rings, ring_spread, slit_rectangle_mesh, to_quadratic_mesh)

E0, NU = 1000.0, 0.3


def _williams(nodes, tip, angle, KI, KII, kappa, mu, upper):
    """Nodal displacement of the exact near-tip field; `upper` marks nodes on the upper face of the crack line
    (theta = +pi) as opposed to the lower (theta = -pi)."""
    ca, sa = np.cos(angle), np.sin(angle)
    d = nodes - tip
    x, y = d @ [ca, sa], d @ [-sa, ca]
    r, th = np.hypot(x, y), np.arctan2(y, x)
    on_line = (np.abs(y) < 1e-12) & (x < -1e-12)
    th = np.where(on_line, np.where(upper, np.pi, -np.pi), th)
    c, s = np.cos(th / 2), np.sin(th / 2)
    pre = np.sqrt(r / (2 * np.pi)) / (2 * mu)
    u1 = KI * pre * c * (kappa - 1 + 2 * s ** 2) + KII * pre * s * (kappa + 1 + 2 * c ** 2)
    u2 = KI * pre * s * (kappa + 1 - 2 * c ** 2) - KII * pre * c * (kappa - 1 - 2 * s ** 2)
    return np.stack([ca * u1 - sa * u2, sa * u1 + ca * u2], axis=1).ravel()


def _exact_case(n, KI, KII, plane_strain, angle=0.0):
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, n, n, (-1.0, 0.0))
    nbase = (n + 1) ** 2
    upper = np.ones(len(nodes), bool)
    upper[nbase:] = False                                    # duplicated nodes are the lower face
    Ep, kappa, D, mu = _elastic_constants(E0, NU, plane_strain)
    tip = np.array(tips[0])
    # rotate the whole configuration by `angle` about the tip
    ca, sa = np.cos(angle), np.sin(angle)
    Rm = np.array([[ca, -sa], [sa, ca]])
    rot = (nodes - tip) @ Rm.T + tip
    U = _williams(rot, tip, angle, KI, KII, kappa, mu, upper)
    return rot, elements, U, tip, Ep


def test_aux_displacement_gradients_match_aux_strains():
    for plane_strain in (False, True):
        Ep, kappa, D, mu = _elastic_constants(E0, NU, plane_strain)
        rng = np.random.default_rng(0)
        r, th = rng.uniform(.1, 2, 6), rng.uniform(-3, 3, 6)
        for sig, du in _aux_fields(r, th, kappa, mu):
            eps = np.linalg.solve(D, sig.T).T
            np.testing.assert_allclose(du[:, 0], eps[:, 0], atol=1e-12)        # u1,1 = eps11


def test_slit_mesh_structure():
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 8, 8, (-1.0, 0.0))
    assert tips == [(0.0, 0.0)]
    assert len(nodes) == 81 + 4                              # x = -1, -0.75, -0.5, -0.25 duplicated; the tip is shared
    assert len(set(elements.ravel())) == len(nodes)
    area = 0.0
    for el in elements:
        c = nodes[el]
        area += 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(c[:, 1], np.roll(c[:, 0], -1)))
    assert area == pytest.approx(4.0)
    with pytest.raises(ValueError):
        slit_rectangle_mesh(-1, 1, -1, 1, 7, 7, (-1.0, 0.0))


@pytest.mark.parametrize("plane_strain", [False, True])
def test_exact_mixed_mode_field(plane_strain):
    KI, KII = 3.0, 1.2
    errs = []
    for n in (20, 40):
        nodes, elements, U, tip, Ep = _exact_case(n, KI, KII, plane_strain)
        res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, plane_strain=plane_strain,
                                  r_inner=0.2, r_outer=0.6)
        errs.append(max(abs(res.K_I - KI) / KI, abs(res.K_II - KII) / KII))
        assert res.J == pytest.approx((KI ** 2 + KII ** 2) / Ep, rel=0.03)
    assert errs[1] < errs[0] and errs[1] < 0.02


def test_rotated_crack_direction():
    KI, KII = 2.0, -0.8
    for angle in (np.pi / 6, -0.9, 2.0):
        nodes, elements, U, tip, Ep = _exact_case(40, KI, KII, False, angle=angle)
        res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=angle, r_inner=0.2, r_outer=0.6)
        assert res.K_I == pytest.approx(KI, rel=0.02)
        assert res.K_II == pytest.approx(KII, rel=0.04)


def test_ring_independence_and_tri3():
    nodes, elements, U, tip, Ep = _exact_case(40, 3.0, 0.0, False)
    rings = [(0.15, 0.4), (0.2, 0.6), (0.3, 0.8)]
    res = fracture_rings(nodes, elements, U, tip, rings, E=E0, nu=NU)
    assert ring_spread(res) < 0.02
    tri = np.vstack([elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]])
    r2 = fracture_parameters(nodes, tri, U, tip, E=E0, nu=NU, r_inner=0.2, r_outer=0.6)
    assert r2.K_I == pytest.approx(3.0, rel=0.03)


def test_bad_inputs():
    nodes, elements, U, tip, _ = _exact_case(8, 1.0, 0.0, False)
    with pytest.raises(ValueError):
        fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, r_inner=0.5, r_outer=0.2)
    with pytest.raises(ValueError):
        fracture_parameters(nodes, elements[:, :2], U, tip, E=E0, nu=NU, r_inner=0.1, r_outer=0.3)


def _solve_plate(W, H, a, nx, ny, sigma, plane_strain=False, face_pressure=0.0, kind="quad4"):
    """Centre-cracked plate x in [-W/2, W/2], y in [-H/2, H/2], crack length 2a, uniform end traction sigma.
    kind: "quad4", "quad8" or "tri6" (the last two use `to_quadratic_mesh`)."""
    nodes, elements, tips = slit_rectangle_mesh(-W / 2, W / 2, -H / 2, H / 2, nx, ny, (-a, a))
    if kind == "tri6":
        elements = np.vstack([elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]])
    if kind in ("quad8", "tri6"):
        nodes, elements = to_quadratic_mesh(nodes, elements)
    el = {"quad4": Quad4PlaneStress, "quad8": Quad8PlaneStress, "tri6": Tri6PlaneStress}[kind]()
    Ep, kappa, D, mu = _elastic_constants(E0, NU, plane_strain)
    n = len(nodes)
    nn = elements.shape[1]
    rows, cols, vals = [], [], []
    for conn in elements:
        ke = el.stiffness(nodes[conn], D, 1.0)
        dofs = np.array([[2 * i, 2 * i + 1] for i in conn]).ravel()
        rows.append(np.repeat(dofs, 2 * nn)); cols.append(np.tile(dofs, 2 * nn)); vals.append(ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n))
    f = np.zeros(2 * n)
    top = np.flatnonzero(np.isclose(nodes[:, 1], H / 2))
    bot = np.flatnonzero(np.isclose(nodes[:, 1], -H / 2))
    for ids, sgn in ((top, 1.0), (bot, -1.0)):
        ids = ids[np.argsort(nodes[ids, 0])]
        if nn in (3, 4):
            for a_, b_ in zip(ids[:-1], ids[1:]):
                le = abs(nodes[b_, 0] - nodes[a_, 0])
                f[2 * a_ + 1] += sgn * sigma * le / 2
                f[2 * b_ + 1] += sgn * sigma * le / 2
        else:                                                 # corner, mid, corner triplets: L/6, 4L/6, L/6
            for k in range(0, len(ids) - 2, 2):
                a_, m_, b_ = ids[k:k + 3]
                le = abs(nodes[b_, 0] - nodes[a_, 0])
                for node, wgt in ((a_, 1 / 6), (m_, 4 / 6), (b_, 1 / 6)):
                    f[2 * node + 1] += sgn * sigma * le * wgt
    if face_pressure:        # the faces behind the right tip (angle 0) are the whole crack: load them once
        f += crack_face_pressure_load(nodes, elements, max(tips), face_pressure, angle=0.0)
    fixed = [2 * bot[np.argmin(nodes[bot, 0])], 2 * bot[np.argmin(nodes[bot, 0])] + 1, 2 * bot[np.argmax(nodes[bot, 0])] + 1]
    free = np.setdiff1d(np.arange(2 * n), fixed)
    U = np.zeros(2 * n)
    U[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return nodes, elements, U, tips


def test_centre_cracked_plate_against_finite_width_correction():
    W, H, a, sigma = 2.0, 6.0, 0.4, 1.0
    nodes, elements, U, tips = _solve_plate(W, H, a, 40, 120, sigma)
    lam = 2 * a / W                                           # Tada, Paris and Irwin finite-width factor (plate of large height)
    handbook = sigma * np.sqrt(np.pi * a) * (1 - 0.025 * lam ** 2 + 0.06 * lam ** 4) * np.sqrt(1 / np.cos(np.pi * lam / 2))
    results = []
    for tip in tips:
        results.append(fracture_rings(nodes, elements, U, np.array(tip),
                                      [(0.1, 0.25), (0.15, 0.3), (0.2, 0.35)], E=E0, nu=NU,
                                      angle=0.0 if tip[0] > 0 else np.pi))
    for res in results:
        assert ring_spread(res) < 0.03
        assert np.mean([r.K_I for r in res]) == pytest.approx(handbook, rel=0.02)   # measured: -1.1 % (plate height 3 W, not infinite)
        assert abs(np.mean([r.K_II for r in res])) < 0.03 * handbook
        assert np.mean([r.consistency for r in res]) < 0.05


def test_crack_face_edges_and_load_balance():
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 20, 20, (-0.4, 0.4))
    tip = np.array(tips[1])                                    # right tip at x = 0.4, crack behind it (angle 0)
    edges, side = crack_face_edges(nodes, elements, tip, 0.0)
    assert len(edges) == 2 * 8 and set(side) == {1.0, -1.0}    # whole crack: 8 edges of length 0.1 on each face
    f = crack_face_pressure_load(nodes, elements, tip, 2.5, 0.0)
    fy = f[1::2]
    assert fy.sum() == pytest.approx(0.0, abs=1e-12)           # equal and opposite on the two faces
    # upper face carries p x 0.8; the two shared tip nodes lose the half edge of each face (net zero there)
    assert fy[fy > 0].sum() == pytest.approx(2.5 * (0.8 - 0.1))


def test_pressurised_faces_equal_remote_tension_in_the_same_plate():
    """Exact identity: remote uniform tension sigma with free faces = free ends with pressure sigma on the faces
    (the uncracked uniform stress state is superposed). Needs the face term; without it the answer is far off."""
    W, H, a, sigma = 2.0, 6.0, 0.4, 1.0
    n1, e1, u1, t1 = _solve_plate(W, H, a, 40, 120, sigma)
    n2, e2, u2, t2 = _solve_plate(W, H, a, 40, 120, 0.0, face_pressure=sigma)
    tip = np.array(t1[1])
    kw = dict(E=E0, nu=NU, r_inner=0.1, r_outer=0.25)
    remote = fracture_parameters(n1, e1, u1, tip, **kw)
    withterm = fracture_parameters(n2, e2, u2, tip, face_pressure=sigma, **kw)
    without = fracture_parameters(n2, e2, u2, tip, **kw)
    assert withterm.K_I == pytest.approx(remote.K_I, rel=2e-3)
    assert withterm.J == pytest.approx(remote.J, rel=5e-3)
    assert abs(withterm.K_II) < 1e-6 * remote.K_I
    assert abs(without.K_I - remote.K_I) > 0.05 * remote.K_I   # the term matters
    # ring independence with the term
    rings = fracture_rings(n2, e2, u2, tip, [(0.1, 0.25), (0.15, 0.3), (0.2, 0.35)], E=E0, nu=NU, face_pressure=sigma)
    assert ring_spread(rings) < 0.03


def test_variable_pressure_matches_equivalent_uniform():
    W, H, a = 2.0, 6.0, 0.4
    n1, e1, u1, t1 = _solve_plate(W, H, a, 40, 120, 0.0, face_pressure=1.0)
    n2, e2, u2, t2 = _solve_plate(W, H, a, 40, 120, 0.0, face_pressure=lambda x1: 1.0 + 0 * x1)
    tip = np.array(t1[1])
    r1 = fracture_parameters(n1, e1, u1, tip, E=E0, nu=NU, r_inner=0.1, r_outer=0.25, face_pressure=1.0)
    r2 = fracture_parameters(n2, e2, u2, tip, E=E0, nu=NU, r_inner=0.1, r_outer=0.25,
                             face_pressure=lambda x1: 1.0 + 0 * x1)
    assert r1.K_I == pytest.approx(r2.K_I, rel=1e-12)


@pytest.mark.parametrize("plane_strain", [False, True])
def test_exact_field_plus_uniform_stress_needs_the_face_term(plane_strain):
    """Williams field (K_I = 3) plus a uniform uniaxial stress sigma: the crack faces then carry the traction of the
    uniform field (a pressure -sigma), and K_I stays 3 only with the face term."""
    KI, sig = 3.0, 2.0
    nodes, elements, U, tip, Ep = _exact_case(40, KI, 0.0, plane_strain)
    nu_eff = NU / (1 - NU) if plane_strain else NU
    uni = np.stack([-nu_eff * sig / Ep * nodes[:, 0], sig / Ep * nodes[:, 1]], axis=1).ravel()
    kw = dict(E=E0, nu=NU, plane_strain=plane_strain, r_inner=0.2, r_outer=0.6)
    with_term = fracture_parameters(nodes, elements, U + uni, tip, face_pressure=-sig, **kw)
    without = fracture_parameters(nodes, elements, U + uni, tip, **kw)
    assert with_term.K_I == pytest.approx(KI, rel=2e-3)
    assert with_term.J == pytest.approx(KI ** 2 / Ep, rel=2e-3)
    assert abs(without.K_I - KI) > 0.3 * KI


@pytest.mark.parametrize("plane_strain", [False, True])
def test_t_stress_of_an_exact_field(plane_strain):
    """Williams field (K_I = 3, K_II = 1) plus a uniform sigma_11 = T: T is recovered, K is not disturbed."""
    KI, KII, Tv = 3.0, 1.0, 5.0
    Ep, _, _, _ = _elastic_constants(E0, NU, plane_strain)
    nu_eff = NU / (1 - NU) if plane_strain else NU
    errs = []
    for n in (20, 40):
        nodes, elements, U, tip, _ = _exact_case(n, KI, KII, plane_strain)
        uni = np.stack([Tv / Ep * nodes[:, 0], -nu_eff * Tv / Ep * nodes[:, 1]], axis=1).ravel()
        res = fracture_parameters(nodes, elements, U + uni, tip, E=E0, nu=NU, plane_strain=plane_strain,
                                  r_inner=0.2, r_outer=0.6)
        errs.append(abs(res.T - Tv) / Tv)
        assert res.K_I == pytest.approx(KI, rel=1e-3) and res.K_II == pytest.approx(KII, rel=1e-3)
    assert errs[1] < errs[0] and errs[1] < 5e-3


def test_t_stress_rotated_crack_and_biaxiality():
    KI, Tv, angle = 2.0, -4.0, 0.7
    nodes, elements, U, tip, Ep = _exact_case(40, KI, 0.0, False, angle=angle)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    # sigma_11 = T along the crack direction (local x1): u = (T/E x1_loc, -nu T/E x2_loc) rotated to global axes
    loc = (nodes - tip) @ rot
    uni_loc = np.stack([Tv / Ep * loc[:, 0], -NU * Tv / Ep * loc[:, 1]], axis=1)
    uni = (uni_loc @ rot.T).ravel()
    res = fracture_parameters(nodes, elements, U + uni, tip, E=E0, nu=NU, angle=angle, r_inner=0.2, r_outer=0.6)
    assert res.T == pytest.approx(Tv, rel=6e-3)
    assert res.biaxiality(0.5) == pytest.approx(Tv * np.sqrt(np.pi * 0.5) / KI, rel=6e-3)


def test_t_stress_centre_cracked_plate_and_pressure_identity():
    W, H, a, sigma = 2.0, 6.0, 0.4, 1.0
    n1, e1, u1, t1 = _solve_plate(W, H, a, 40, 120, sigma)
    n2, e2, u2, t2 = _solve_plate(W, H, a, 40, 120, 0.0, face_pressure=sigma)
    tip = np.array(max(t1))
    rings = [(0.1, 0.25), (0.15, 0.3), (0.2, 0.35)]
    remote = fracture_rings(n1, e1, u1, tip, rings, E=E0, nu=NU)
    assert ring_spread(remote, "T") < 0.01
    T_over_sigma = np.mean([r.T for r in remote]) / sigma
    assert -1.25 < T_over_sigma < -1.0                                   # infinite-plate value is -1; measured -1.13
    press = fracture_rings(n2, e2, u2, tip, rings, E=E0, nu=NU, face_pressure=sigma)
    for a_, b_ in zip(remote, press):                                     # exact identity of the two loadings
        assert b_.T == pytest.approx(a_.T, rel=1e-4)


def test_t_stress_small_crack_approaches_infinite_plate_value():
    W, H, a = 2.0, 6.0, 0.2
    nodes, elements, U, tips = _solve_plate(W, H, a, 80, 240, 1.0)
    h = W / 80
    res = fracture_rings(nodes, elements, U, np.array(max(tips)), [(2 * h, 5 * h), (3 * h, 7 * h)], E=E0, nu=NU)
    assert -1.08 < np.mean([r.T for r in res]) < -0.98                   # measured -1.028 (2a/W = 0.2)


def _side_flags(nodes, elements):
    upper = np.ones(len(nodes), bool)
    for e in elements:
        cy = nodes[e, 1].mean()
        for k in e:
            if abs(nodes[k, 1]) < 1e-12 and nodes[k, 0] < -1e-12:
                upper[k] = cy > 0
    return upper


@pytest.mark.parametrize("kind", ["quad8", "tri6"])
def test_quadratic_elements_exact_field_with_t(kind):
    KI, KII, Tv = 3.0, 1.0, 5.0
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 20, 20, (-1.0, 0.0))
    if kind == "tri6":
        elements = np.vstack([elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]])
    nodes, elements = to_quadratic_mesh(nodes, elements)
    Ep, kappa, D, mu = _elastic_constants(E0, NU, False)
    tip = np.array(tips[0])
    U = _williams(nodes, tip, 0.0, KI, KII, kappa, mu, _side_flags(nodes, elements))
    uni = np.stack([Tv / Ep * nodes[:, 0], -NU * Tv / Ep * nodes[:, 1]], axis=1).ravel()
    res = fracture_parameters(nodes, elements, U + uni, tip, E=E0, nu=NU, r_inner=0.2, r_outer=0.6)
    assert res.K_I == pytest.approx(KI, rel=1e-3) and res.K_II == pytest.approx(KII, rel=1e-3)
    assert res.T == pytest.approx(Tv, rel=1e-3)
    assert res.consistency < 5e-3


def test_to_quadratic_mesh_keeps_the_slit_open_and_counts_nodes():
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 6, 6, (-1.0, 0.0))
    qn, qe = to_quadratic_mesh(nodes, elements)
    assert qe.shape == (36, 8)
    n_edges = 2 * 6 * 7 + 4 * 6                                # shared edges once; the open slit adds its own edges
    assert len(qn) == len(nodes) + (36 * 4 + n_edges_free(qe[:, :4])) // 2
    tn, te = to_quadratic_mesh(nodes, np.vstack([elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]]))
    assert te.shape[1] == 6
    up, lo = crack_face_edges(qn, qe, np.array(tips[0]))[0], None
    assert up.shape[1] == 3


def n_edges_free(quads):
    """Number of free (boundary) edges of a Quad4 connectivity, used to count the quadratic mesh's mid nodes."""
    from fea_engine.fracture import _boundary_edges
    return len(_boundary_edges(quads))


def test_quad8_centre_cracked_plate_is_accurate_on_a_coarser_mesh():
    W, H, a = 2.0, 6.0, 0.4
    nodes, elements, U, tips = _solve_plate(W, H, a, 20, 60, 1.0, kind="quad8")
    res = fracture_rings(nodes, elements, U, np.array(max(tips)), [(0.1, 0.3), (0.15, 0.4)], E=E0, nu=NU)
    reference = 1.2300                                         # Quad4, 40 x 120 (measured above)
    assert np.mean([r.K_I for r in res]) == pytest.approx(reference, rel=0.005)
    assert ring_spread(res) < 0.01
    assert np.mean([r.T for r in res]) == pytest.approx(-1.133, abs=0.02)


@pytest.mark.parametrize("kind", ["quad8", "tri6"])
def test_quadratic_face_pressure_identity(kind):
    W, H, a, sigma = 2.0, 6.0, 0.4, 1.0
    n1, e1, u1, t1 = _solve_plate(W, H, a, 20, 60, sigma, kind=kind)
    n2, e2, u2, t2 = _solve_plate(W, H, a, 20, 60, 0.0, face_pressure=sigma, kind=kind)
    tip = np.array(max(t1))
    kw = dict(E=E0, nu=NU, r_inner=0.1, r_outer=0.3)
    remote = fracture_parameters(n1, e1, u1, tip, **kw)
    press = fracture_parameters(n2, e2, u2, tip, face_pressure=sigma, **kw)
    assert press.K_I == pytest.approx(remote.K_I, rel=1e-3)
    assert press.J == pytest.approx(remote.J, rel=1e-3)
    assert press.T == pytest.approx(remote.T, rel=3e-3)       # the 1/r auxiliary field needs a finer mesh than K does


def test_crack_direction_pure_modes_and_known_values():
    from fea_engine.fracture import crack_direction
    for crit in ("mts", "gmax"):
        r = crack_direction(2.0, 0.0, crit)
        assert r.angle == pytest.approx(0.0, abs=1e-6) and r.K_eq == pytest.approx(2.0, rel=1e-6)
    r = crack_direction(0.0, 1.0, "mts")                        # classical: arccos(1/3) = 70.53 degrees, K_eq = 2/sqrt(3)
    assert r.degrees == pytest.approx(-70.5288, abs=1e-3) and r.K_eq == pytest.approx(2 / np.sqrt(3), rel=1e-9)
    r = crack_direction(0.0, 1.0, "gmax")                       # Hussain et al.: 75.2 degrees for pure mode II
    assert r.degrees == pytest.approx(-75.236, abs=0.01)
    assert crack_direction(0.0, -1.0, "gmax").degrees == pytest.approx(75.236, abs=0.01)


def test_crack_direction_consistency():
    from fea_engine.fracture import _hpr_energy, crack_direction
    for KI, KII in ((1.0, 0.05), (1.0, 0.5), (1.0, 1.0), (0.3, -0.8)):
        m, g = crack_direction(KI, KII, "mts"), crack_direction(KI, KII, "gmax")
        assert np.sign(m.angle) == np.sign(g.angle) == -np.sign(KII)
        assert g.K_eq ** 2 >= KI ** 2 + KII ** 2 - 1e-12         # the best kink releases at least the straight G
        assert g.K_eq ** 2 == pytest.approx(_hpr_energy(g.angle, KI, KII), rel=1e-9)
        mirror = crack_direction(KI, -KII, "mts")
        assert mirror.angle == pytest.approx(-m.angle) and mirror.K_eq == pytest.approx(m.K_eq)
    # the two criteria agree to about a degree at small K_II / K_I
    assert abs(crack_direction(1.0, 0.05, "mts").degrees - crack_direction(1.0, 0.05, "gmax").degrees) < 1.0
    # numerical maximisation of the hoop stress agrees with the closed form
    th = np.linspace(-np.pi * 0.99, np.pi * 0.99, 200001)
    hoop = np.cos(th / 2) * (1.0 * np.cos(th / 2) ** 2 - 1.5 * 0.5 * np.sin(th))
    assert np.degrees(th[np.argmax(hoop)]) == pytest.approx(crack_direction(1.0, 0.5, "mts").degrees, abs=2e-3)


def test_crack_direction_from_a_fracture_result_and_errors():
    from fea_engine.fracture import crack_direction
    nodes, elements, U, tip, Ep = _exact_case(40, 2.0, 0.8, False, angle=0.4)
    res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=0.4, r_inner=0.2, r_outer=0.6)
    kink = res.kink("mts")
    assert kink.degrees == pytest.approx(crack_direction(2.0, 0.8, "mts").degrees, abs=0.3)
    assert kink.global_direction(0.4) == pytest.approx(0.4 + kink.angle)
    with pytest.raises(NotImplementedError):
        crack_direction(1.0, 0.5, "k2zero")
    with pytest.raises(ValueError):
        crack_direction(1.0, 0.5, "nope")


# ---- curved cracks (item 241) ------------------------------------------------------------------------------------
from functools import lru_cache


@lru_cache(maxsize=None)
def _curved_plate(c, xb, nx=40, ny=120, W=2.0, H=6.0, xa=-0.4, sigma=1.0):
    """Plate with a parabolic slit y = c x^2 (a sheared slit mesh) from x = xa to x = xb, uniform vertical tension."""
    nodes, elements, tips = slit_rectangle_mesh(-W / 2, W / 2, -H / 2, H / 2, nx, ny, (xa, xb))
    nodes = nodes.copy()
    nodes[:, 1] += c * nodes[:, 0] ** 2
    Ep, kappa, D, mu = _elastic_constants(E0, NU, False)
    el = Quad4PlaneStress()
    n = len(nodes)
    rows, cols, vals = [], [], []
    for conn in elements:
        ke = el.stiffness(nodes[conn], D, 1.0)
        dofs = np.array([[2 * i, 2 * i + 1] for i in conn]).ravel()
        rows.append(np.repeat(dofs, 8)); cols.append(np.tile(dofs, 8)); vals.append(ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * n, 2 * n))
    f = np.zeros(2 * n)
    top = [i * (ny + 1) + ny for i in range(nx + 1)]
    bot = [i * (ny + 1) for i in range(nx + 1)]
    for ids, sgn in ((top, 1.0), (bot, -1.0)):
        for a_, b_ in zip(ids[:-1], ids[1:]):
            dx = abs(nodes[b_, 0] - nodes[a_, 0])
            f[2 * a_ + 1] += sgn * sigma * dx / 2
            f[2 * b_ + 1] += sgn * sigma * dx / 2
    fixed = [2 * bot[0], 2 * bot[0] + 1, 2 * bot[-1] + 1]
    free = np.setdiff1d(np.arange(2 * n), fixed)
    U = np.zeros(2 * n)
    U[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return nodes, elements, U, f


def _compliance_G(c, xt, h):
    """Energy release rate at the tip x = xt of the parabolic crack from the change of f.u under fixed load."""
    _, _, up, fp = _curved_plate(c, xt + h)
    _, _, um, fm = _curved_plate(c, xt - h)
    xs = np.linspace(xt - h, xt + h, 4001)
    length = np.trapezoid(np.sqrt(1 + (2 * c * xs) ** 2), xs) if hasattr(np, "trapezoid") else np.trapz(np.sqrt(1 + (2 * c * xs) ** 2), xs)
    return 0.5 * (fp @ up - fm @ um) / length


def test_crack_tip_geometry_of_a_parabolic_crack():
    from fea_engine.fracture import crack_tip_geometry
    c, xt = 0.25, 0.4
    nodes, elements, U, f = _curved_plate(c, xt)
    tip = np.array([xt, c * xt ** 2])
    geo = crack_tip_geometry(nodes, elements, tip, 0.3)
    assert np.degrees(geo.angle) == pytest.approx(np.degrees(np.arctan(2 * c * xt)), abs=0.7)
    assert geo.curvature == pytest.approx(2 * c / (1 + (2 * c * xt) ** 2) ** 1.5, rel=0.15)
    straight = _curved_plate(0.0, 0.4)
    g0 = crack_tip_geometry(straight[0], straight[1], np.array([0.4, 0.0]), 0.3)
    assert g0.angle == pytest.approx(0.0, abs=1e-6) and abs(g0.curvature) < 1e-6
    with pytest.raises(ValueError):
        crack_tip_geometry(straight[0], straight[1], np.array([0.4, 0.0]), 0.02)


def test_curved_crack_matches_energy_release_rate_from_compliance():
    c, xt, h = 0.25, 0.4, 0.05
    nodes, elements, U, f = _curved_plate(c, xt)
    tip = np.array([xt, c * xt ** 2])
    G = _compliance_G(c, xt, h)
    res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle="auto", r_inner=0.1, r_outer=0.3)
    assert res.curvature_ratio == pytest.approx(0.14, abs=0.03)
    assert res.J == pytest.approx(G, rel=0.025)                 # measured 0.3 % on the finer mesh of the exploration
    assert res.J_from_K == pytest.approx(G, rel=0.04)
    assert abs(res.K_II) > 0.1 * res.K_I * 0.2                    # a curved crack under this load is mixed mode
    exact = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=np.arctan(2 * c * xt),
                                r_inner=0.1, r_outer=0.3)
    assert res.K_I == pytest.approx(exact.K_I, rel=0.01)        # the measured tangent is as good as the analytic one


def test_straight_crack_energy_release_rate_check_and_curvature_warning():
    G0 = _compliance_G(0.0, 0.4, 0.05)
    n, e, U, f = _curved_plate(0.0, 0.4)
    res = fracture_parameters(n, e, U, np.array([0.4, 0.0]), E=E0, nu=NU, angle="auto", r_inner=0.1, r_outer=0.3)
    assert res.J == pytest.approx(G0, rel=0.02) and res.curvature_ratio < 1e-3
    c, xt = 0.5, 0.4
    nodes, elements, U2, f2 = _curved_plate(c, xt)
    with pytest.warns(RuntimeWarning, match="curvature"):
        fracture_parameters(nodes, elements, U2, np.array([xt, c * xt ** 2]), E=E0, nu=NU, angle="auto",
                            r_inner=0.1, r_outer=0.3)
    with pytest.raises(ValueError):
        fracture_parameters(nodes, elements, U2, np.array([xt, c * xt ** 2]), E=E0, nu=NU, angle="bad",
                            r_inner=0.1, r_outer=0.3)


# ---- initial strain and body force (item 240) -------------------------------------------------------------------
def _thermal_case(n, plane_strain, a=0.004, angle=0.0, KI=3.0):
    """Williams field (K_I) plus the free thermal expansion of a linear temperature field eps0 = a x_loc (1, 1, 0):
    that expansion is compatible and stress free, so the stress is the Williams stress, J = K_I^2 / E' and T = 0,
    but the total displacement gradient is not the mechanical one."""
    nodes, elements, U, tip, Ep = _exact_case(n, KI, 0.0, plane_strain, angle=angle)
    ca, sa = np.cos(angle), np.sin(angle)
    loc = (nodes - tip) @ np.array([[ca, -sa], [sa, ca]])         # local coordinates (x1, x2) of every node
    x, y = loc[:, 0], loc[:, 1]
    um_loc = np.stack([a * (x ** 2 / 2 - y ** 2 / 2), a * x * y], axis=1)
    um = (um_loc @ np.array([[ca, sa], [-sa, ca]])).ravel()       # back to global components
    e0 = np.column_stack([a * x, a * x, 0 * x])                   # isotropic: invariant under rotation
    return nodes, elements, U + um, e0, tip, Ep


@pytest.mark.parametrize("plane_strain", [False, True])
def test_thermal_terms_recover_the_mechanical_field(plane_strain):
    KI = 3.0
    errs = []
    for n in (20, 40, 80):
        nodes, elements, U, e0, tip, Ep = _thermal_case(n, plane_strain)
        res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, plane_strain=plane_strain, r_inner=0.2,
                                  r_outer=0.6, initial_strain=e0)
        errs.append(abs(res.K_I - KI) / KI)
        if n == 40:
            assert res.J == pytest.approx(KI ** 2 / Ep, rel=0.03) and abs(res.T) < 0.005
            without = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, plane_strain=plane_strain,
                                          r_inner=0.2, r_outer=0.6)
            assert abs(without.K_I - KI) > 0.3 * KI               # the terms matter
    assert errs[0] > errs[1] > errs[2] and errs[1] < 2e-3


def test_thermal_terms_rotated_crack_and_validation():
    nodes, elements, U, e0, tip, Ep = _thermal_case(40, False, angle=0.6)
    res = fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=0.6, r_inner=0.2, r_outer=0.6,
                              initial_strain=e0)
    assert res.K_I == pytest.approx(3.0, rel=2e-3) and res.J == pytest.approx(9.0 / Ep, rel=0.03)
    with pytest.raises(ValueError):
        fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=0.6, r_inner=0.2, r_outer=0.6,
                            initial_strain=e0[:, :2])
    with pytest.raises(ValueError):
        fracture_parameters(nodes, elements, U, tip, E=E0, nu=NU, angle=0.6, r_inner=0.2, r_outer=0.6,
                            body_force=np.zeros((len(nodes), 3)))


def test_thermal_initial_strain_helper():
    from fea_engine.fracture import thermal_initial_strain
    e = thermal_initial_strain(1e-5, np.array([0.0, 10.0]), nu=0.3, plane_strain=True)
    assert e.shape == (2, 3) and e[1, 0] == pytest.approx(1e-5 * 10 * 1.3) and e[1, 2] == 0
    assert thermal_initial_strain(1e-5, np.array([10.0]))[0, 1] == pytest.approx(1e-4)


def test_body_force_terms_with_a_manufactured_field():
    """Williams field plus u_m for sigma_22 = -b y (zero on the crack line) in equilibrium with a body force b in y.
    The crack faces stay traction free, K_I = 3, K_II = 0 and J = K_I^2 / E. Without the body-force terms the
    interaction integral returns K_II = -0.66."""
    KI, b = 3.0, 5.0
    errs = []
    for n in (20, 40, 80):
        nodes, elements, U, tip, Ep = _exact_case(n, KI, 0.0, False)
        x, y = nodes[:, 0], nodes[:, 1]
        um = np.stack([NU * b * x * y / E0, -NU * b * x ** 2 / (2 * E0) - b * y ** 2 / (2 * E0)], axis=1).ravel()
        bf = np.column_stack([0 * x, b + 0 * x])
        res = fracture_parameters(nodes, elements, U + um, tip, E=E0, nu=NU, r_inner=0.2, r_outer=0.6, body_force=bf)
        errs.append(abs(res.K_II))                                # the true K_II is zero
        if n == 40:
            assert res.J == pytest.approx(KI ** 2 / Ep, rel=0.03) and res.K_I == pytest.approx(KI, rel=1e-3)
            without = fracture_parameters(nodes, elements, U + um, tip, E=E0, nu=NU, r_inner=0.2, r_outer=0.6)
            assert abs(without.K_II) > 0.5                        # the antisymmetric body force shows up as K_II
    assert errs[0] > errs[1] > errs[2] and errs[1] < 1e-3
