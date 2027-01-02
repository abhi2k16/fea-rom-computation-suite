# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced unit cell with plasticity: POD and empirical cubature (roadmap item 278)."""
import numpy as np
import pytest

fea = pytest.importorskip("fea_engine")

from rom_engine import ReducedCell, cell_snapshots                           # noqa: E402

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
