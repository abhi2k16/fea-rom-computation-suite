# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_contact_hertz.py -- closed-form Hertz line / wedge contact, and the
exact Signorini indent of a plane-strain block (contact_hertz.py).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine.contact_hertz import (
    e_star,
    hertz_line_half_width,
    hertz_line_peak,
    hertz_line_pressure,
    wedge_load_from_a,
    wedge_half_width,
    wedge_pressure,
    indent_hertz_cylinder,
    indent_wedge,
)


class TestClosedForm:
    def test_e_star_plane_strain(self):
        assert e_star(210000.0, 0.3) == pytest.approx(210000.0 / (1.0 - 0.09))

    def test_e_star_plane_stress(self):
        assert e_star(210000.0, 0.3, plane_strain=False) == pytest.approx(210000.0)

    def test_hertz_pressure_integrates_to_P(self):
        P, R, Estar = 4000.0, 10.0, 2.3e5
        a = hertz_line_half_width(P, R, Estar)
        x = np.linspace(-a, a, 2001)
        p = hertz_line_pressure(x, P, R, Estar)
        assert p[len(x) // 2] == pytest.approx(hertz_line_peak(P, a), rel=1e-6)
        assert p[0] == pytest.approx(0.0, abs=1e-9)
        assert p[-1] == pytest.approx(0.0, abs=1e-9)
        Pint = float(np.trapz(p, x)) if hasattr(np, "trapz") else float(np.trapezoid(p, x))
        assert Pint == pytest.approx(P, rel=1e-3)

    def test_zero_load(self):
        assert hertz_line_half_width(0.0, 10.0, 1e5) == 0.0
        assert np.all(hertz_line_pressure(np.linspace(-1, 1, 5), 0.0, 10.0, 1e5) == 0.0)

    def test_wedge_load_inverts(self):
        a, theta, Estar = 0.4, np.deg2rad(6.0), 2.3e5
        P = wedge_load_from_a(a, theta, Estar)
        assert wedge_half_width(P, theta, Estar) == pytest.approx(a, rel=1e-4)
        x = np.linspace(-a, a, 4001)
        x = x[np.abs(x) > 1e-6]
        p = wedge_pressure(x, a, theta, Estar)
        trap = getattr(np, "trapezoid", None) or np.trapz
        assert float(trap(p, x)) == pytest.approx(P, rel=2e-2)
        assert p[np.argmin(np.abs(x))] > p[np.argmax(np.abs(x))]


class TestIndentHertz:
    def test_cylinder_a_and_p0_against_hertz(self):
        E, nu, R, delta = 2.1e5, 0.3, 10.0, 0.04
        res = indent_hertz_cylinder(R, delta, E=E, nu=nu, nx=28, ny=14, W=8.0, H=8.0)
        Estar = e_star(E, nu)
        a = hertz_line_half_width(res.P, R, Estar)
        p0 = hertz_line_peak(res.P, a)
        assert res.n_active >= 4
        assert res.P > 0.0
        assert res.a_fe == pytest.approx(a, rel=0.18)
        p0_fe = float(res.pressure.max())
        assert p0_fe == pytest.approx(p0, rel=0.22)
        # shape on the inner patch, using Hertz a from the measured load
        band = (res.x > 0.15 * a) & (res.x < 0.85 * a) & (res.pressure > 0)
        assert band.sum() >= 3
        p_th = hertz_line_pressure(res.x, res.P, R, Estar)
        rel = np.abs(res.pressure[band] - p_th[band]) / p0
        assert float(rel.mean()) < 0.20

    def test_deeper_indent_gives_larger_load(self):
        kw = dict(E=2.1e5, nu=0.3, nx=20, ny=10, W=8.0, H=8.0)
        shallow = indent_hertz_cylinder(10.0, 0.02, **kw)
        deep = indent_hertz_cylinder(10.0, 0.05, **kw)
        assert deep.P > shallow.P
        assert deep.a_fe > shallow.a_fe * 0.9

    def test_wedge_pressure_shape(self):
        theta = np.deg2rad(6.0)
        res = indent_wedge(theta, 0.05, E=2.1e5, nu=0.3, nx=28, ny=14, W=6.0, H=6.0)
        assert res.n_active >= 4
        Estar = e_star(2.1e5, 0.3)
        a = wedge_half_width(res.P, theta, Estar)
        assert res.a_fe == pytest.approx(a, rel=0.25)
        # log peak: pressure falls from the centre toward the edge
        active = res.pressure > 1e-8 * max(float(res.pressure.max()), 1.0)
        xa, pa = res.x[active], res.pressure[active]
        inner = xa < 0.4 * xa.max()
        outer = xa > 0.7 * xa.max()
        assert inner.any() and outer.any()
        assert float(pa[inner].mean()) > float(pa[outer].mean())
