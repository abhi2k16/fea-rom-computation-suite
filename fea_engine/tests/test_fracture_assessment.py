# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Formulas for the stress intensity factor: tables of NASA TM-83200, limiting cases, finite element results, ranges."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import fea_engine.fracture_assessment as fa
from fea_engine import D_plane_stress, Material
from fea_engine.elements import Quad8PlaneStress
from fea_engine.fracture import fracture_parameters, slit_rectangle_mesh, to_quadratic_mesh

PI = np.pi
# Newman & Raju (1981), Tables 1 and 2: boundary correction F for 2 phi / pi = 0, 1/8 ... 1 (rows of three: a/t = 0.2, 0.5, 0.8)
EMBEDDED = {0.2: "0.450 0.473 0.514 0.531 0.556 0.605 0.643 0.678 0.745 0.750 0.794 0.884 0.838 0.893 1.015 0.905 0.978 1.176 0.951 1.042 1.329 "
                 "0.978 1.083 1.438 0.987 1.097 1.480",
            0.4: "0.632 0.660 0.721 0.656 0.685 0.749 0.715 0.748 0.821 0.789 0.826 0.905 0.857 0.900 0.995 0.914 0.964 1.105 0.954 1.014 1.211 "
                 "0.978 1.046 1.285 0.987 1.056 1.312",
            1.0: "0.986 1.009 1.060 0.986 1.009 1.058 0.986 1.008 1.050 0.986 1.006 1.035 0.986 1.006 1.036 0.986 1.008 1.059 0.986 1.010 1.093 "
                 "0.986 1.012 1.114 0.986 1.013 1.121",
            2.0: "0.709 0.713 0.720 0.703 0.707 0.714 0.686 0.690 0.697 0.658 0.662 0.669 0.622 0.625 0.633 0.579 0.582 0.592 0.536 0.539 0.552 "
                 "0.503 0.506 0.522 0.490 0.494 0.511"}
CORNER = {0.2: "0.555 0.761 1.288 0.633 0.840 1.340 0.753 0.988 1.522 0.871 1.141 1.705 0.973 1.277 1.850 1.055 1.397 2.008 1.115 1.495 2.118 "
               "1.159 1.580 2.263 1.156 1.610 2.450",
          0.4: "0.791 0.990 1.397 0.774 0.952 1.297 0.824 0.997 1.310 0.893 1.067 1.346 0.964 1.140 1.384 1.026 1.210 1.458 1.075 1.273 1.528 "
               "1.117 1.334 1.627 1.132 1.365 1.788",
          1.0: "1.162 1.275 1.487 1.111 1.207 1.378 1.079 1.160 1.290 1.064 1.134 1.219 1.059 1.121 1.180 1.063 1.123 1.191 1.078 1.140 1.231 "
               "1.109 1.176 1.301 1.159 1.233 1.416",
          2.0: "0.800 0.826 0.862 0.787 0.811 0.837 0.756 0.776 0.793 0.722 0.738 0.750 0.683 0.697 0.704 0.640 0.653 0.660 0.600 0.612 0.624 "
               "0.579 0.590 0.611 0.586 0.597 0.625"}


def _difference(table, r, k):
    """Formula minus table, relative to the largest value of the case as in the report; rows: angle, columns: depth."""
    v = np.array(table[r].split(), float).reshape(9, 3)
    phi, d, a = np.arange(9)[:, None] * PI / 16, np.array([0.2, 0.5, 0.8]), 1.0
    Q = 1 + 1.464 * min(r, 1 / r) ** 1.65
    return (k(a, a / r, d, phi) / np.sqrt(PI * a / Q) - v) / v.max(axis=0)


@pytest.mark.parametrize("r", [0.2, 0.4, 1.0, 2.0])
def test_embedded_crack_against_the_nasa_table(r):
    assert np.abs(_difference(EMBEDDED, r, lambda a, c, d, p: fa.k_embedded_crack(1.0, a, c, 2 * a / d, p))).max() < 0.055


@pytest.mark.parametrize("r", [0.2, 0.4, 1.0, 2.0])
def test_corner_crack_against_the_nasa_table(r):
    e = _difference(CORNER, r, lambda a, c, d, p: fa.k_corner_crack(1.0, a, c, a / d, p))
    assert np.abs(e[1:8]).max() < 0.06                                       # inside the body
    assert e[[0, 8]].min() > -0.03 and e[[0, 8]].max() < 0.08                 # at the surfaces the formula is higher


def test_limits_of_the_elliptical_cracks():
    assert fa.k_embedded_crack(1.0, 1.0, 1.0, 1e9) == pytest.approx(fa.k_penny_crack(1.0, 1.0), rel=2e-3)
    both = fa.k_surface_crack(100.0, 2.0, 2.0, 1e9, [0, PI / 2])              # half circle in a thick body: largest at the surface
    assert both[0] > both[1]
    assert both[0] / (100 * np.sqrt(PI * np.sqrt(PI * 2.0 ** 2 / 2))) == pytest.approx(0.65, abs=0.005)      # Murakami: 0.65
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        long = fa.k_surface_crack(1.0, 1.0, 1e7, 1e9)                         # very long crack: edge crack, 1.12
        assert long / np.sqrt(PI) == pytest.approx(1.12, abs=0.011)
    for k in (lambda r: fa.k_surface_crack(1.0, 1.0, 1 / r, 2.0, [0, 0.8, PI / 2]), lambda r: fa.k_corner_crack(1.0, 1.0, 1 / r, 2.0, [0, 0.8, PI / 2]),
              lambda r: fa.k_embedded_crack(1.0, 1.0, 1 / r, 4.0, [0, 0.8, PI / 2])):
        assert np.allclose(k(1.0), k(1.0 + 1e-9), rtol=2e-3)                  # the two forms of each formula meet at a = c
    wide, narrow = fa.k_surface_crack(1.0, 1.0, 1.0, 2.0), fa.k_surface_crack(1.0, 1.0, 1.0, 2.0, W=5.0)
    assert 1.0 < narrow / wide < 1.15


def test_centre_crack_formulas_agree_and_small_cracks_give_the_wide_plate():
    a = np.linspace(0.01, 0.35, 12)
    t, f, b = (fa.k_centre_crack(1.0, a, 1.0, k) for k in ("tada", "feddersen", "brown"))
    assert np.allclose(f, t, rtol=0.004) and np.allclose(b, t, rtol=0.012)
    assert fa.k_centre_crack(1.0, 1.0) == pytest.approx(np.sqrt(PI))
    assert fa.k_centre_crack(1.0, 1.0, 1e6) == pytest.approx(np.sqrt(PI))
    for k in (fa.k_edge_crack, fa.k_double_edge_crack):
        assert k(1.0, 1.0, 1e6) == pytest.approx(k(1.0, 1.0), rel=0.003)


def _finite_element_K(a, symmetry, nx, W=1.0, H=6.0):
    """Mode I factor of a strip of width ``W`` in unit tension with a crack from its left edge; Quad8, all elements equal.

    ``symmetry``: "left" (centre crack, half a plate), "right" (two edge cracks, half a plate) or None (one edge crack)."""
    nodes, elems, tips = slit_rectangle_mesh(0, W, -H / 2, H / 2, nx, 2 * round(nx * H / 4), (0, a))
    nodes, elems = to_quadratic_mesh(nodes, elems)
    ke = Quad8PlaneStress().stiffness(nodes[elems[0]], D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)), 1.0)
    d, n = np.stack([2 * elems, 2 * elems + 1], axis=2).reshape(len(elems), -1), 2 * len(nodes)
    K = sp.coo_matrix((np.tile(ke.ravel(), len(elems)), (np.repeat(d, 16, axis=1).ravel(), np.tile(d, (1, 16)).ravel())), shape=(n, n)).tocsc()
    F = np.zeros(n)
    for y, sign in ((H / 2, 1.0), (-H / 2, -1.0)):
        i = np.flatnonzero(np.isclose(nodes[:, 1], y)); i = i[np.argsort(nodes[i, 0])]
        for k in range(0, len(i) - 2, 2):
            F[2 * i[k:k + 3] + 1] += sign * (nodes[i[k + 2], 0] - nodes[i[k], 0]) * np.array([1, 4, 1]) / 6
    low = np.flatnonzero(np.isclose(nodes[:, 1], -H / 2)); p, q = low[nodes[low, 0].argmin()], low[nodes[low, 0].argmax()]
    if symmetry is None:
        fixed = [2 * p, 2 * p + 1, 2 * q + 1]
    else:
        fixed = np.r_[2 * np.flatnonzero(np.isclose(nodes[:, 0], 0 if symmetry == "left" else W)), 2 * p + 1]
    free, U, r = np.setdiff1d(np.arange(n), fixed), np.zeros(n), min(a, W - a)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    return fracture_parameters(nodes, elems, U, np.array(tips[0]), E=1.0, nu=0.3, r_inner=0.25 * r, r_outer=0.7 * r).K_I


@pytest.mark.parametrize("symmetry, a, formula, tol", [("left", 0.4, lambda a: fa.k_centre_crack(1.0, a, 2.0), 0.005),
                                                       ("right", 0.4, lambda a: fa.k_double_edge_crack(1.0, a, 2.0), 0.005),
                                                       ("right", 0.6, lambda a: fa.k_double_edge_crack(1.0, a, 2.0), 0.010),
                                                       (None, 0.4, lambda a: fa.k_edge_crack(1.0, a, 1.0), 0.010)])
def test_formulas_against_fracture_parameters(symmetry, a, formula, tol):
    """The error of meshes without special elements at the tip falls in proportion to the element size: two meshes give the limit."""
    coarse, fine = (_finite_element_K(a, symmetry, nx) for nx in (20, 40))
    assert fine == pytest.approx(formula(a), rel=0.02)
    assert 2 * fine - coarse == pytest.approx(formula(a), rel=tol)


def test_the_printed_double_edge_formula_is_too_high():
    limit = 2 * _finite_element_K(0.4, "right", 40) - _finite_element_K(0.4, "right", 20)
    assert fa.k_double_edge_crack(1.0, 0.4, 2.0, "polynomial") / limit == pytest.approx(1.015, abs=0.004)


def test_specimens_and_practical_cases():
    assert fa.k_compact_tension(1.0, 1.0, 1.0, 0.5) == pytest.approx(9.66, abs=0.01)                          # values of ASTM E399
    assert fa.k_bend_specimen(1.0, 1.0, 1.0, 0.5) == pytest.approx(4 * 2.66, abs=0.02)
    K = fa.k_dcb(100.0, 20.0, 3.0, 60.0)                                                                       # G = 12 P^2 a^2 / (B^2 h^3 E)
    assert fa.g_from_k(70e3, 0.3, K, plane_strain=False) == pytest.approx(12 * 100 ** 2 * 60 ** 2 / (20 ** 2 * 3 ** 3 * 70e3))
    # pin in a hole: half of (tension at both ends) plus half of (pair of forces that open the crack)
    a, load = 10.0, 500.0
    assert fa.k_loaded_hole_cracks(0.0, a, load) == pytest.approx(0.5 * load / np.sqrt(PI * a))
    assert fa.k_loaded_hole_cracks(40.0, a, 0.0) == pytest.approx(0.5 * fa.k_centre_crack(40.0, a))
    flat = 2.0 * 500.0 / 10.0                                                                                  # hoop stress of the pipe
    assert fa.k_pipe_axial_crack(2.0, 1e-3, 500.0, 10.0) == pytest.approx(fa.k_centre_crack(flat, 1e-3), rel=1e-6)
    assert fa.k_pipe_axial_crack(2.0, 50.0, 500.0, 10.0) / fa.k_centre_crack(flat, 50.0) == pytest.approx(np.sqrt(1 + 1.255 * 0.5 - 0.0135 * 0.25))


def test_k_and_g_are_inverse():
    for strain in (True, False):
        assert fa.g_from_k(210e3, 0.3, fa.k_from_g(210e3, 0.3, 12.0, strain), plane_strain=strain) == pytest.approx(12.0)
    assert fa.g_from_k(210e3, 0.3, 0.0, 0.0, 100.0) == pytest.approx(1.3 * 100 ** 2 / 210e3)
    # Comet (Roylance 2001): G_c = 300 in lb/in^2, E = 11e6 psi, hoop stress 20,000 psi; the text prints 2.62 in
    assert (fa.k_from_g(11e6, 0.3, 300.0, plane_strain=False) / 20e3) ** 2 / PI == pytest.approx(2.626, abs=1e-3)


@pytest.mark.parametrize("call", [lambda: fa.k_centre_crack(1.0, 0.4, 1.0, "brown"), lambda: fa.k_edge_crack(1.0, 0.7, 1.0),
                                  lambda: fa.k_surface_crack(1.0, 9.0, 9.0, 10.0), lambda: fa.k_corner_crack(1.0, 1.0, 10.0, 10.0),
                                  lambda: fa.k_embedded_crack(1.0, 1.0, 1.0, 10.0, W=3.0), lambda: fa.k_compact_tension(1.0, 1.0, 1.0, 0.1),
                                  lambda: fa.k_bend_specimen(1.0, 1.0, 1.0, 0.5, S=8.0), lambda: fa.k_dcb(1.0, 1.0, 1.0, 5.0),
                                  lambda: fa.k_pipe_axial_crack(1.0, 1.0, 5.0, 1.0)])
def test_warning_outside_the_range(call):
    with pytest.warns(RuntimeWarning, match="outside the verified range"):
        call()


@pytest.mark.parametrize("call", [lambda: fa.k_centre_crack(1.0, 0.5, 1.0), lambda: fa.k_edge_crack(1.0, 1.0, 1.0), lambda: fa.k_double_edge_crack(1.0, 0.6, 1.0),
                                  lambda: fa.k_surface_crack(1.0, 10.0, 10.0, 10.0), lambda: fa.k_centre_crack(1.0, -1.0),
                                  lambda: fa.k_centre_crack(1.0, 0.1, 1.0, "other"), lambda: fa.k_pipe_axial_crack(1.0, 70.0, 100.0, 1.0)])
def test_impossible_input_is_refused(call):
    with pytest.raises(ValueError):
        call()


def test_no_warning_inside_the_range_and_arrays_work():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fa.k_surface_crack(1.0, np.array([1.0, 2.0])[:, None], 4.0, 10.0, np.linspace(0, PI, 7)).shape == (2, 7)
        K = fa.k_surface_crack(1.0, 2.0, 4.0, 10.0, np.linspace(0, PI, 7))
        assert np.allclose(K, K[::-1])                                         # symmetric front
        assert fa.k_edge_crack([1.0, 2.0], 0.1, 1.0).shape == (2,)


# ------------------------------------------------------------------ item 260: yielding at the crack tip
def test_plastic_zone_and_opening_ratios():
    K, s = 30.0, 400.0
    assert fa.plastic_zone(K, s) / (K / s) ** 2 == pytest.approx(0.318, abs=5e-4)
    assert fa.plastic_zone(K, s, "dugdale") / (K / s) ** 2 == pytest.approx(0.393, abs=5e-4)
    assert fa.plastic_zone(K, s) / fa.plastic_zone(K, s, plane_strain=True) == pytest.approx(3.0)
    assert fa.crack_opening(K, 70e3, s, "irwin") / fa.crack_opening(K, 70e3, s) == pytest.approx(1.273, abs=1e-3)
    with pytest.raises(ValueError):
        fa.plastic_zone(K, s, "dugdale", plane_strain=True)


def test_shape_of_the_plastic_zone():
    K, s = 30.0, 400.0
    ahead = fa.plastic_zone_shape(0.0, K, s)
    assert ahead == pytest.approx(0.5 * fa.plastic_zone(K, s))                                       # redistribution doubles it
    assert fa.plastic_zone_shape(0.0, K, s, nu=1 / 3, plane_strain=True) == pytest.approx(ahead / 9)
    t = np.linspace(-PI, PI, 201)
    assert np.allclose(fa.plastic_zone_shape(t, K, s), K ** 2 / (4 * PI * s ** 2) * (1 + 1.5 * np.sin(t) ** 2 + np.cos(t)))     # Janssen et al., Section 3.4
    strain = fa.plastic_zone_shape(t, K, s, plane_strain=True)
    assert np.all(strain <= fa.plastic_zone_shape(t, K, s) + 1e-15) and abs(t[strain.argmax()]) > PI / 4       # two lobes, smaller
    assert fa.plastic_zone_shape(0.0, 0.0, s, K_II=K) == pytest.approx(3 * K ** 2 / (2 * PI * s ** 2))          # pure shear: 3 tau^2


def test_opening_in_a_wide_plate():
    E, s, a = 70e3, 400.0, 10.0
    small = fa.crack_opening_wide_plate(8.0, a, E, s)
    assert small == pytest.approx(fa.crack_opening(fa.k_centre_crack(8.0, a), E, s), rel=1e-3)
    assert fa.crack_opening_wide_plate(300.0, a, E, s) > 1.3 * fa.crack_opening(fa.k_centre_crack(300.0, a), E, s)
    with pytest.raises(ValueError):
        fa.crack_opening_wide_plate(400.0, a, E, s)


def test_k_with_yielding():
    stress, a, s = 200.0, 10.0, 400.0                                                                  # wide plate: K^2 = pi a stress^2 / (1 - (stress / s)^2 / 2)
    K = fa.k_with_yielding(lambda x: fa.k_centre_crack(stress, x), a, s)
    assert K == pytest.approx(stress * np.sqrt(PI * a / (1 - 0.5 * (stress / s) ** 2)))
    assert fa.k_centre_crack(stress, a) < fa.k_with_yielding(lambda x: fa.k_centre_crack(stress, x), a, s, plane_strain=True) < K
    with pytest.raises(ValueError, match="no solution"):
        fa.k_with_yielding(lambda x: fa.k_centre_crack(700.0, x), a, s)
    with pytest.raises(ValueError, match="no solution"):
        fa.k_with_yielding(lambda x: fa.k_centre_crack(390.0, x, 30.0), a, s)


def test_validity_of_the_pressure_vessel():
    """Roylance (2001): K_Ic = 41 MPa sqrt(m), yield 330 MPa, hoop stress 247.5 MPa, wall 5 mm."""
    K = 41 * np.sqrt(1000)
    a = (K / 247.5) ** 2 / PI
    assert a == pytest.approx(8.74, abs=0.01) and a / 1.12 ** 2 == pytest.approx(6.96, abs=0.01)
    with pytest.warns(RuntimeWarning) as w:
        v = fa.check_validity(K, 330.0, a, thickness=5.0)
    assert len(w) == 2 and "yielding" in str(w[0].message) and "K_Ic is not the right toughness" in str(w[1].message)
    assert v.needed == pytest.approx(38.6, abs=0.1) and not v.ok and not v.small_yielding and v.plane_strain is False and v.state == "between"


def test_validity_of_a_thick_part_and_of_a_sheet():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = fa.check_validity(30 * np.sqrt(1000), 1500.0, 20.0, ligament=40.0, thickness=25.0)          # high-strength steel
    assert v.ok and v.small_yielding and v.plane_strain and v.state == "plane strain"
    sheet = fa.check_validity(60 * np.sqrt(1000), 400.0, 100.0, ligament=100.0, thickness=2.0, warn=False)
    assert sheet.small_yielding and sheet.plane_strain is False and sheet.state == "plane stress" and len(sheet.problems) == 1
    assert fa.check_validity(1.0, 400.0, 10.0).state == "unknown"
