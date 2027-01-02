# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fibre cell with given fibre centres, and the test case of Liu, Bessa & Liu (2016) (roadmap item 277)."""
import os
import sys

import numpy as np
import pytest

from fea_engine import fibre_cell_mesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "unit_cell"))
import liu2016_fibre_cell as liu                                              # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def test_given_centres_give_the_requested_fraction():
    mesh, phase = liu.mesh(0.7)
    p = mesh.nodes[mesh.elements[:, :3]]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert area[phase == 1].sum() / area.sum() == pytest.approx(0.30, abs=1e-5)
    assert area.sum() == pytest.approx(60 * np.pi / 0.30, rel=1e-6)          # 60 fibres of radius 1


def test_bad_centres_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        fibre_cell_mesh(0.3, "random", centres=[[0.2, 0.2], [0.21, 0.2]])
    with pytest.raises(ValueError, match="random"):
        fibre_cell_mesh(0.3, "square", centres=[[0.5, 0.5]])
    with pytest.raises(ValueError):
        fibre_cell_mesh(0.3, "random", centres=[0.5, 0.5])


def test_elastic_constants_of_the_article():
    E, nu = liu.elastic(0.45)
    assert E == pytest.approx(156.4, rel=0.005)
    assert nu == pytest.approx(0.39, abs=0.005)


@pytest.mark.parametrize("case", ["tension", "shear"])
def test_plastic_response_near_the_article(case):
    strains = np.array([.002, .004, .006, .01, .015, .02])
    stress = liu.curve(0.7, "linear", case, strains)
    ref = liu.article()["linear", case]
    ref = ref[(ref[:, 0] >= 0.01) & (ref[:, 0] <= 0.02)]
    ratio = np.interp(ref[:, 0], strains, stress) / ref[:, 1]
    assert (ratio > 0.97).all() and (ratio < 1.07).all()                     # coarse mesh: a little too stiff
