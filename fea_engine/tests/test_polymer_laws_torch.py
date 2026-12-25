# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Epoxy laws with automatic gradients.  The formulas and the way derivatives are carried through the implicit steps are tested without
torch, with small dual numbers; the tests marked ``needs_torch`` repeat it with ``torch.autograd``."""
import numpy as np
import pytest

from fea_engine import CrackingMaterial, GlassyPolymerMaterial, ViscoplasticCell
from fea_engine import polymer_laws_torch as pl
from fea_engine.mesh import rectangle_mesh
from fea_engine.torch_sparse_solver import _HAS_TORCH

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch is not installed")
LY556 = dict(E=3740.7, slope=-0.0177, g_inf=0.02, sigma_0=7.5)
CRACK = dict(LY556, strength=74.5, toughness=20.0)
T = np.linspace(0, 500, 26)[1:]
CASES = {"pull": (LY556, dict(times=T, strain=1e-4 * T)), "shear": (LY556, dict(times=T, strain=2e-4 * T, component=4)),
         "sudden load and creep": (LY556, dict(times=np.r_[0.0, np.geomspace(1, 1e4, 12)], stress=np.full(13, 45.0))),
         "pull until it cracks": (CRACK, dict(times=4 * T, strain=1e-4 * 4 * T, size=1.0)),
         "press, then pull": (CRACK, dict(times=2 * T, strain=np.r_[-2e-4 * T[:12], np.linspace(-0.03, 0.12, 13)], size=1.0))}


class Dual:
    """Value and derivative in one direction."""
    __array_priority__ = 100

    def __init__(self, v, d=None):
        self.v = np.asarray(v, float)
        self.d = np.zeros(self.v.shape) if d is None else np.broadcast_to(np.asarray(d, float), self.v.shape)

    def __add__(a, b): b = dual(b); return Dual(a.v + b.v, a.d + b.d)
    def __mul__(a, b): b = dual(b); return Dual(a.v * b.v, a.d * b.v + a.v * b.d)
    def __truediv__(a, b): b = dual(b); return Dual(a.v / b.v, (a.d - a.v / b.v * b.d) / b.v)
    def __neg__(a): return Dual(-a.v, -a.d)
    def __sub__(a, b): return a + (-dual(b))
    def __rsub__(a, b): return dual(b) - a
    def __rtruediv__(a, b): return dual(b) / a
    def __getitem__(a, i): return Dual(a.v[i], a.d[i])
    __radd__, __rmul__ = __add__, __mul__


def dual(a):
    return a if isinstance(a, Dual) else Dual(a)


def rule(f, df):
    return staticmethod(lambda a: Dual(f(dual(a).v), df(dual(a).v) * dual(a).d))


class DualOps:
    exp, expm1 = rule(np.exp, np.exp), rule(np.expm1, np.exp)
    log, log1p = rule(np.log, lambda x: 1 / x), rule(np.log1p, lambda x: 1 / (1 + x))
    tanh, sqrt = rule(np.tanh, lambda x: 1 - np.tanh(x) ** 2), rule(np.sqrt, lambda x: 0.5 / np.sqrt(x))
    const = staticmethod(dual)
    stop = staticmethod(lambda a: dual(a).v)

    @staticmethod
    def where(c, a, b):
        a, b = dual(a), dual(b)
        return Dual(np.where(c, a.v, b.v), np.where(c, a.d, b.d))

    @staticmethod
    def einsum(rule, *a):
        a = [dual(x) for x in a]
        d = sum(np.einsum(rule, *[x.d if i == k else x.v for i, x in enumerate(a)]) for k in range(len(a)))
        return Dual(np.einsum(rule, *[x.v for x in a]), d)


def full(kw):
    return {**dict(strain=None, stress=None, component=0, decades=range(-3, 17), a_T=1.0, size=None), **kw}


def values(params, kw):
    return np.array(pl._replay(pl._NumpyOps, params, **full(kw)))


def slope(params, kw, name):
    """Derivative with respect to one parameter by central differences."""
    h = 1e-5 * max(abs(params[name]), 1e-2)
    return (values({**params, name: params[name] + h}, kw) - values({**params, name: params[name] - h}, kw)) / (2 * h)


@pytest.mark.parametrize("case", CASES)
def test_values_are_those_of_the_numpy_materials(case):
    p, kw = CASES[case]
    m = GlassyPolymerMaterial.from_decades(p["E"], 0.35, p["slope"], p["g_inf"], p["sigma_0"])
    if "strength" in p:
        m = CrackingMaterial(m, p["strength"], p["toughness"])
    cell, y, c = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), [m]), [], kw.get("component", 0)
    for i, t in enumerate(kw["times"]):
        load = dict(strain=np.where(np.arange(6) == c, kw["strain"][i], np.nan)) if "strain" in kw else dict(stress=np.where(np.arange(6) == c, kw["stress"][i], 0.0))
        E, S = cell.step(t - cell.time, tol=1e-11, **load)
        y.append(S[c] if "strain" in kw else E[c])
    assert values(p, kw) == pytest.approx(np.array(y), rel=1e-7, abs=1e-9 * np.abs(y).max())
    if "strength" in p:
        assert y[-1] < 0.9 * max(y)                                               # it did crack


@pytest.mark.parametrize("case", CASES)
def test_derivatives_through_the_implicit_steps(case):
    p, kw = CASES[case]
    for name in dict(p, alpha=0.13, nu=0.35, **({"crack_alpha": 0.13} if "strength" in p else {})):
        q = {**pl.DEFAULTS, **p}
        d = pl._replay(DualOps, {k: Dual(v, 1.0 if k == name else 0.0) for k, v in q.items()}, **full(kw))
        got, ref = np.array([float(x.d) for x in d]), slope(q, kw, name)
        assert np.array([float(x.v) for x in d]) == pytest.approx(values(q, kw), rel=1e-9, abs=1e-9)
        bad = np.abs(got - ref) > 1e-4 * np.abs(ref).max() + 1e-7 * np.abs(values(q, kw)).max() / max(abs(q[name]), 1e-2)          # alpha drops out in tension
        assert bad.sum() <= 1, (name, got, ref)                                    # one step may contain a kink


def made_from(p, noise=0.0):
    r = np.random.default_rng(0)
    out = []
    for name in ("pull", "sudden load and creep"):
        kw = CASES[name][1]
        y = values(p, kw)
        out.append(dict(kw, data=y * (1 + noise * r.normal(size=len(y)))))
    return out


def test_fit_with_differences_finds_the_parameters():
    p, res = pl.fit(made_from(LY556), dict(E=3300.0, sigma_0=6.0), bounds=dict(E=(2e3, 5e3), sigma_0=(2, 20)),
                    fixed=dict(slope=LY556["slope"], g_inf=LY556["g_inf"]), gradients="difference")
    assert p["E"] == pytest.approx(3740.7, rel=1e-3) and p["sigma_0"] == pytest.approx(7.5, rel=1e-3) and res.success


def test_wrong_input_is_refused():
    kw = CASES["pull"][1]
    with pytest.raises(ValueError, match="unknown"):
        values(dict(LY556, sigma=1.0), kw)
    with pytest.raises(ValueError, match="element size"):
        values(CRACK, kw)
    with pytest.raises(ValueError, match="either"):
        values(LY556, dict(kw, stress=kw["strain"]))
    with pytest.raises(ValueError, match="one data value"):
        pl.fit([dict(kw, data=[1.0])], dict(E=1.0), gradients="difference")
    if not _HAS_TORCH:
        with pytest.raises(ImportError):
            pl.point_test(LY556, **kw)


@needs_torch
@pytest.mark.parametrize("case", CASES)
def test_torch_values_and_gradients(case):
    import torch
    p, kw = CASES[case]
    q = {k: torch.tensor(float(v), dtype=torch.float64, requires_grad=True) for k, v in p.items()}
    y = pl.point_test(q, **kw)
    assert y.dtype == torch.float64 and y.detach().numpy() == pytest.approx(values(p, kw), rel=1e-9, abs=1e-9)
    d = {k: pl._replay(DualOps, {n: Dual(v, 1.0 if n == k else 0.0) for n, v in p.items()}, **full(kw)) for k in p}
    for j in (3, len(y) // 2, len(y) - 1):
        g = torch.autograd.grad(y[j], list(q.values()), retain_graph=True, allow_unused=True)
        for k, v in zip(q, g):
            assert (0.0 if v is None else float(v)) == pytest.approx(float(d[k][j].d), rel=1e-6, abs=1e-12)


@needs_torch
def test_fit_with_torch_gradients_finds_all_four_parameters():
    p, res = pl.fit(made_from(LY556), dict(E=3300.0, slope=0.02, g_inf=0.05, sigma_0=6.0),
                    bounds=dict(E=(2e3, 5e3), slope=(-1, 1), g_inf=(0, 0.6), sigma_0=(1, 40)), gradients="torch")
    q = made_from(LY556)
    for t in q:
        assert values(p, {k: v for k, v in t.items() if k != "data"}) == pytest.approx(t["data"], rel=2e-3)
    assert p["E"] == pytest.approx(3740.7, rel=5e-3) and res.success


@needs_torch
def test_cuda_gives_the_same():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    p, kw = CASES["pull until it cracks"]
    assert pl.point_test(p, device="cuda", **kw).cpu().numpy() == pytest.approx(values(p, kw), rel=1e-9, abs=1e-9)
