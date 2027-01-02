# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced unit cell with plasticity: POD and empirical cubature (roadmap item 278)."""
import numpy as np
import pytest

fea = pytest.importorskip("fea_engine")

from rom_engine import ReducedCell, ReducedCellMaterial, cell_snapshots      # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

TIMES = np.linspace(0.125, 1.0, 8)
FIBRE = fea.material.Material(E=500.0, nu=0.19)
_MESH = fea.fibre_cell_mesh(0.3, "square", h=0.35)


def make(sigma_y=None):
    mesh, phase = _MESH
    kw = {"curve": [(0, 0.5), (0.04, 0.7), (1, 2.62)]} if sigma_y is None else {"sigma_y": sigma_y}
    return fea.ViscoplasticCell(mesh, [fea.ViscoplasticMaterial(E=100.0, nu=0.3, **kw), FIBRE], phase)


def tension(t):
    return [0.02 * t, np.nan, 0, np.nan, 0, 0]


@pytest.fixture(scope="module")
def training():
    W, S = cell_snapshots(make(), TIMES, strain=tension)
    e, s = make().run(TIMES, strain=tension)
    return W, S, e, s


def test_all_modes_and_points_reproduce_the_full_cell(training):
    W, S, e, s = training
    rom = ReducedCell(make(), W, S)
    er, sr = rom.run(TIMES, strain=tension)
    assert np.allclose(sr, s, rtol=0, atol=1e-6 * np.abs(s).max())
    assert np.allclose(er, e, rtol=0, atol=1e-8)
    assert np.allclose(rom.fluctuation(), W[:, -1], rtol=0, atol=1e-6 * np.abs(W).max())


@pytest.mark.parametrize("modes, points, limit", [(6, 60, 1e-3), (4, 20, 2e-2)])
def test_few_points(training, modes, points, limit):
    W, S, e, s = training
    cell = make()
    rom = ReducedCell(cell, W, S, n_modes=modes, n_points=points)
    assert rom.n_modes == modes and rom.n_points <= points
    assert (rom.weights > 0).all()
    matrix = cell.at[0]
    assert rom.weights.sum() == pytest.approx(cell.w[matrix].sum())           # the volume of the matrix is exact
    assert np.isin(rom.points, matrix).all()                                  # the elastic fibre needs no points
    sr = rom.run(TIMES, strain=tension)[1]
    assert np.abs(sr - s).max() < limit * np.abs(s).max()


def test_elastic_cell_and_its_tangent():
    full = make(sigma_y=1e9)
    W, S = [], []
    for i in range(6):
        w, s = cell_snapshots(make(sigma_y=1e9), [1.0], strain=1e-3 * np.eye(6)[i])
        W.append(w)
        S.append(s)
    rom = ReducedCell(make(sigma_y=1e9), np.hstack(W), np.concatenate(S), n_points=40)
    C = full.tangent()
    assert np.allclose(rom.tangent(), C, rtol=0, atol=1e-7 * np.abs(C).max())
    load = np.array([2.0, -1.0, 0.0, 0.5, 0.0, 0.0]) * 1e-3
    assert np.allclose(rom.step(1.0, strain=load)[1], C @ load, rtol=0, atol=1e-8)


def test_prescribed_stress_and_unloading(training):
    W, S, e, s = training
    rom = ReducedCell(make(), W, S, n_points=60)
    rom.step(1.0, strain=tension(1.0))
    assert abs(rom.stress[1]) < 1e-8 and rom.stress[0] > 0.5
    rom.step(1.0, strain=[np.nan, np.nan, 0, np.nan, 0, 0])                   # take the load off
    assert np.abs(rom.stress[[0, 1, 3]]).max() < 1e-8
    assert rom.strain[0] > 0.005                                              # plastic strain stays


def test_wrong_input_is_refused(training):
    W, S, *_ = training
    with pytest.raises(ValueError):
        ReducedCell(make(), W[:-3], S)
    with pytest.raises(ValueError):
        ReducedCell(make(), W, S, n_points=1)
    with pytest.raises(ValueError):
        ReducedCell(make(), 0 * W, S)


# ---------------------------------------------------------------- the reduced cell as a material (roadmap item 281)
def _rich_rom():
    W, S = [], []
    for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 0), (1, 1, 0)]:
        v = 0.03 * np.array(d, float) / np.linalg.norm(d)
        w, s = cell_snapshots(make(), TIMES, strain=lambda t: [v[0] * t, v[1] * t, 0, v[2] * t, 0, 0])
        W.append(w)
        S.append(s)
    return ReducedCell(make(), np.hstack(W), np.concatenate(S), n_modes=12, n_points=60)


@pytest.fixture(scope="module")
def rom():
    return _rich_rom()


def test_material_equals_the_single_cell_at_every_point(rom):
    material = ReducedCellMaterial(rom, block=3)                              # smaller than the number of points
    first = np.zeros((7, 6))
    first[:, [0, 1, 3]] = np.random.default_rng(1).normal(0, 0.01, (7, 3))
    state = material.virgin(7)
    _, _, middle = material.update(first, state, 1.0)
    sig, T, _ = material.update(-0.5 * first, middle, 1.0)
    assert not state[0].any() and not state[1].any()                          # the old state is kept
    for i in range(7):
        rom.reset()
        rom.step(1.0, strain=first[i])
        assert np.allclose(sig[i], rom.step(1.0, strain=-0.5 * first[i])[1], rtol=0, atol=1e-8)
        assert np.allclose(T[i], rom.tangent(), rtol=0, atol=1e-6)


def test_patch_test_with_plasticity(rom):
    """A distorted mesh with a linear displacement on its boundary: every point has the same strain and the cell's stress."""
    nodes = np.array([[0, 0], [0.9, 0], [2, 0], [0, 1.2], [1.25, 0.8], [2, 0.9], [0, 2], [1.1, 2], [2, 2]], float)
    elements = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    boundary = np.array([0, 1, 2, 3, 5, 6, 7, 8])
    fixed = np.sort(np.r_[2 * boundary, 2 * boundary + 1])
    e11, e22, g12 = 0.012, -0.004, 0.008
    u = np.column_stack([e11 * nodes[:, 0] + g12 * nodes[:, 1], e22 * nodes[:, 1]])
    structure = fea.ViscoplasticStructure((nodes, elements), [ReducedCellMaterial(rom)], fixed, kind="plane strain")
    x = structure.step(1.0, displacement=u.ravel()[fixed], tol=1e-10)
    assert np.allclose(x, u.ravel(), rtol=0, atol=1e-9)                       # the free node follows
    rom.reset()
    expected = rom.step(1.0, strain=[e11, e22, 0, g12, 0, 0])[1]
    assert structure.p.min() > 0
    assert np.allclose(structure.sig, expected, rtol=0, atol=1e-7)
