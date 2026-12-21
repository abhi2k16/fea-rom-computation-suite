# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Cost estimator for polynomial/tensor against hyper-reduced evaluation (roadmap item 220)."""
import json
from pathlib import Path

import numpy as np
import pytest

from rom_engine import (compare_evaluation_cost, crossover_points, hyper_reduced_ops, lepage_crossover,
                        lepage_quadratic_ops, panel_cubic_products, polynomial_ops, time_evaluation)

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.parametrize("r,b", [(5, 1), (20, 256), (100, 7)])
def test_tensor_count_matches_paper_formula(r, b):
    assert polynomial_ops(r, 2, b, "tensor") == lepage_quadratic_ops(r, 1, b)[0] == 2*b*r**3 + b*r**2 - b*r


def test_paper_crossover_examples_and_batch_independence():
    assert [lepage_crossover(r) for r in (20, 40, 100)] == [51, 202, 1256]   # paper: ~50, ~200, 1256
    for b in (1, 256):
        tensor, hyper = lepage_quadratic_ops(20, 51, b)
        assert hyper <= tensor
        assert lepage_quadratic_ops(20, 52, b)[1] > lepage_quadratic_ops(20, 52, b)[0]


def test_unique_form_counts_coefficients_and_scales_with_batch():
    r = 56
    assert r*(r+1)//2 + r*(r+1)*(r+2)//6 == 1596 + 30856 == 32452   # quadratic + cubic coefficients per row
    assert polynomial_ops(r, 3, 16) == 16*polynomial_ops(r, 3, 1)
    assert polynomial_ops(8, 3) < polynomial_ops(8, 3, form="tensor")


def test_hyper_count_linear_in_m_and_crossover_is_consistent():
    r = 12
    P = polynomial_ops(r, 3)
    f = lambda m: hyper_reduced_ops(r, m, 1, *panel_cubic_products(r, m))
    mc = crossover_points(P, f)
    assert f(mc) <= P < f(mc + 1)
    assert crossover_points(P, lambda m: 10**12 + m) == 0
    assert hyper_reduced_ops(r, 40, 3) == 3*hyper_reduced_ops(r, 40, 1)


def test_compare_reports_mismatch_and_tie():
    assert compare_evaluation_cost(100, 200)["predicted"] == "polynomial"
    assert compare_evaluation_cost(200, 100)["predicted"] == "hyper-reduced"
    assert compare_evaluation_cost(100, 200, 1.0, 0.5)["agreement"] == "MISMATCH"
    assert compare_evaluation_cost(100, 200, 1.0, 2.0)["agreement"] == "agree"
    assert compare_evaluation_cost(100, 200, 1.0, 1.05)["agreement"] == "tie"


def test_panel_prediction_against_recorded_benchmark():
    cubic, direct = DOCS / "cubature_cubic_online.json", DOCS / "cubature_direct_online.json"
    if not (cubic.exists() and direct.exists()):
        pytest.skip("recorded benchmark not present")
    c, d = json.loads(cubic.read_text()), json.loads(direct.read_text())
    r, m = 56, 897
    P = polynomial_ops(r, 3)
    H = hyper_reduced_ops(r, m, 1, *panel_cubic_products(r, m))
    single = compare_evaluation_cost(P, H, c["single_s"], d["single_s"])
    batch = compare_evaluation_cost(16*P, 16*H, c["batch16_s"], d["batch16_s"])
    assert single["predicted"] == batch["predicted"] == "polynomial"
    assert single["agreement"] == "agree"                  # polynomial faster for one release
    # 16 releases: direct was 3.5 % faster on that run; operation counts do not see it
    assert batch["measured"] in ("tie", "hyper-reduced")


def test_time_evaluation_runs():
    t, per = time_evaluation(lambda Q: Q @ Q.T, np.ones((4, 8)), repeats=3, min_seconds=0.005)
    assert t > 0 and per == pytest.approx(t/8)
