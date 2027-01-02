# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Self-consistent clustering analysis of a periodic cell (roadmap item 279)."""
import numpy as np
import pytest

fea = pytest.importorskip("fea_engine")

from fea_engine.material import D_solid3d                                     # noqa: E402
from fea_engine.mesh import rectangle_mesh                                    # noqa: E402
from rom_engine import ClusteringCell                                         # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

A = fea.material.Material(E=100.0, nu=0.3)
B = fea.material.Material(E=500.0, nu=0.19)
FIBRE = D_solid3d(B)
MATRIX = fea.ViscoplasticMaterial(E=100.0, nu=0.3, curve=[(0, 0.5), (0.04, 0.7), (1, 2.62)])
LOAD = [0.02, np.nan, 0, np.nan, 0, 0]


def laminate():
    phase = np.zeros((45, 45), int)
    phase[:15] = 1
    return phase


def disc(n=63, fraction=0.3):
    x = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    return (X ** 2 + Y ** 2 <= fraction / np.pi).astype(int)


def test_elastic_laminate_is_exact():
    cell = ClusteringCell(laminate(), [D_solid3d(A), FIBRE], 1)
    ref = fea.laminate_stiffness([2 / 3, 1 / 3], [A, B], "x")
    assert np.allclose(cell.tangent(), ref, rtol=0, atol=1e-9 * ref.max())


@pytest.mark.parametrize("load", [LOAD, [np.nan, np.nan, 0, 0.02, 0, 0]], ids=["tension", "shear"])
def test_plastic_laminate_agrees_with_finite_elements(load):
    mesh = rectangle_mesh(3.0, 1.0, 3, 1)
    phase = (mesh.nodes[mesh.elements][:, :, 0].mean(axis=1) < 1.0).astype(int)
    full = fea.ViscoplasticCell(mesh, [MATRIX, FIBRE], phase)
    sca = ClusteringCell(laminate(), [MATRIX, FIBRE], 1)
    for t in (0.25, 0.5, 1.0):
        strain = [t * v for v in load]
        e_full, s_full = full.step(1.0, strain=strain, tol=1e-11)
        e, s = sca.step(1.0, strain=strain, tol=1e-11)
        assert np.allclose(s, s_full, rtol=0, atol=1e-8)
        assert np.allclose(e, e_full, rtol=0, atol=1e-10)


def test_uniform_cell_follows_the_material():
    cell = ClusteringCell(np.zeros((9, 9), int), [MATRIX], 4)
    point = fea.ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), MATRIX)
    assert np.allclose(cell.step(1.0, strain=LOAD)[1], point.step(1.0, strain=LOAD)[1], rtol=0, atol=1e-8)


def test_interaction_tensors():
    cell = ClusteringCell(disc(), [D_solid3d(A), FIBRE], [6, 3])
    assert cell.fractions.sum() == pytest.approx(1.0)
    cD = cell.fractions[:, None, None, None] * cell.interaction()
    scale = np.abs(cD).max()
    assert np.abs(cD - cD.transpose(1, 0, 3, 2)).max() < 1e-12 * scale       # c_I D_IJ = c_J D_JI (transposed)
    assert np.abs(cD.sum(axis=0)).max() < 1e-12 * scale                      # a fluctuation has no mean
    assert (cell.phase_of[cell.labels] == disc()).all()                      # a cluster lies in one phase


def test_elastic_stiffness_of_a_fibre_cell():
    mesh, phase = fea.fibre_cell_mesh(0.3, "square", h=0.15)
    ref = fea.UnitCell(mesh, [A, B], phase).solve()
    k = np.ix_([0, 1, 3], [0, 1, 3])
    for n in (1, 16):
        C = ClusteringCell(disc(127), [D_solid3d(A), FIBRE], n).tangent()
        assert np.abs(C[k] - ref[k]).max() < 2e-3 * ref[k].max()


def test_self_consistent_reference_beats_a_fixed_one():
    load = [0.05, np.nan, 0, np.nan, 0, 0]
    out = {}
    for name in ("regression", "shear", "fixed", "tangent"):
        cell = ClusteringCell(disc(), [MATRIX, FIBRE], [8, 4], reference=name)
        out[name] = cell.run(np.linspace(0.1, 1, 10), strain=lambda t: [t * v for v in load])[1][-1, 0]
        assert abs(cell.stress[1]) < 1e-7
    fine = ClusteringCell(disc(), [MATRIX, FIBRE], [48, 24])
    ref = fine.run(np.linspace(0.1, 1, 10), strain=lambda t: [t * v for v in load])[1][-1, 0]
    for name in ("regression", "shear"):
        assert abs(out[name] - ref) < 0.3 * abs(out["fixed"] - ref)


def test_tangent_agrees_with_finite_differences():
    first = np.array([0.012, -0.004, 0.0, 0.006, 0.0, 0.0])

    def run(e):
        cell = ClusteringCell(disc(31), [MATRIX, FIBRE], [4, 2], reference="fixed")
        return cell, cell.step(1.0, strain=e, tol=1e-12)[1].copy()
    cell, _ = run(first)
    h = 1e-6
    fd = np.column_stack([(run(first + h * d)[1] - run(first - h * d)[1]) / (2 * h) for d in np.eye(6)])
    assert np.abs(cell.tangent() - fd).max() < 1e-4 * np.abs(fd).max()


def test_shear_has_no_volume_change_to_fit():
    cell = ClusteringCell(disc(), [MATRIX, FIBRE], [8, 4])
    cell.run(np.linspace(0.1, 1, 10), strain=lambda t: [np.nan, np.nan, 0, 0.05 * t, 0, 0])
    lam, mu = cell.reference_lame
    assert mu < 0.3 * cell._lame0[1]                                       # followed the softening
    assert lam / (2 * (lam + mu)) == pytest.approx(0.3, abs=0.01)           # kept the ratio


def test_strain_back_to_exactly_zero():
    cell = ClusteringCell(disc(31), [MATRIX, FIBRE], [4, 2])
    cell.step(1.0, strain=LOAD)
    e, s = cell.step(1.0, strain=[0, np.nan, 0, 0, 0, 0])
    assert abs(e[0]) < 1e-12 and abs(e[3]) < 1e-12 and s[0] < 0           # pushed back into compression
    assert np.isfinite(s).all()


def test_unloading_reset_and_wrong_input():
    cell = ClusteringCell(disc(31), [MATRIX, FIBRE], [4, 2])
    cell.step(1.0, strain=LOAD)
    cell.step(1.0, strain=[np.nan, np.nan, 0, np.nan, 0, 0])
    assert np.abs(cell.stress[[0, 1, 3]]).max() < 1e-7 and cell.strain[0] > 0.005
    cell.reset()
    assert not cell.stress.any() and cell.time == 0
    for kw in (dict(n_clusters=0), dict(reference="other")):
        with pytest.raises(ValueError):
            ClusteringCell(disc(31), [MATRIX, FIBRE], **kw)
    with pytest.raises(ValueError):
        ClusteringCell(disc(31) + 2, [MATRIX, FIBRE])
