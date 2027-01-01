# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Formulas for the stress intensity factor: tables of NASA TM-83200, limiting cases, finite element results, ranges."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import warnings

import numpy as np
import pytest

import fea_engine.fracture_assessment as fa
from fea_engine import FESystem, Material, D_plane_stress
from fea_engine.elements import Quad8PlaneStress
from fea_engine.fracture import fracture_rings, slit_rectangle_mesh, to_quadratic_mesh
from fea_engine.mesh import Mesh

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


def _finite_element_K(x0, crack, width, symmetry, nx=40, H=6.0):
    """Mode I factor of a strip in tension, Quad8.  ``symmetry``: "left", "right" (that edge is a symmetry line) or None."""
    nodes, elems, tips = slit_rectangle_mesh(x0, x0 + width, -H / 2, H / 2, nx, 2 * round(nx * H / width / 4), crack)
    nodes, elems = to_quadratic_mesh(nodes, elems)
    mat = Material(E=200e3, nu=0.3, rho=1.0)
    s = FESystem(Mesh(nodes=nodes, elements=elems, dim=2), Quad8PlaneStress(), thickness=1.0, sparse=True)
    s.assemble_stiffness(D_plane_stress(mat), thickness=1.0)
    for y, sign in ((H / 2, 1.0), (-H / 2, -1.0)):
        i = np.flatnonzero(np.isclose(nodes[:, 1], y)); i = i[np.argsort(nodes[i, 0])]
        for k in range(0, len(i) - 2, 2):
            le = nodes[i[k + 2], 0] - nodes[i[k], 0]
            s.F[2 * i[k:k + 3] + 1] += sign * le * np.array([1, 4, 1]) / 6
    far = np.flatnonzero(np.isclose(nodes[:, 1], -H / 2)); p, q = far[nodes[far, 0].argmin()], far[nodes[far, 0].argmax()]
    if symmetry is None:
        s.fix_dofs([p], [0, 1]); s.fix_dofs([q], [1])
    else:
        x = x0 if symmetry == "left" else x0 + width
        s.fix_dofs(np.flatnonzero(np.isclose(nodes[:, 0], x)), [0]); s.fix_dofs([p], [1])
    U, a = s.solve_static(), crack[1] - crack[0]
    rings = fracture_rings(nodes, elems, U, np.array(tips[0]), [(0.3 * a, 0.7 * a), (0.4 * a, 0.8 * a)], E=200e3, nu=0.3)
    return np.mean([r.K_I for r in rings])


def test_formulas_against_fracture_parameters():
    measured = {}
    for a in (0.2, 0.4):                                                      # full width 2, or 1 for the edge crack
        measured["centre", a] = _finite_element_K(0.0, (0.0, a), 1.0, "left") / fa.k_centre_crack(1.0, a, 2.0)
        measured["double", a] = _finite_element_K(0.0, (0.0, a), 1.0, "right") / fa.k_double_edge_crack(1.0, a, 2.0)
        measured["edge", a] = _finite_element_K(0.0, (0.0, a), 1.0, None) / fa.k_edge_crack(1.0, a, 1.0)
    print(measured)
    assert np.allclose(list(measured.values()), 1.0, atol=0.01)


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
