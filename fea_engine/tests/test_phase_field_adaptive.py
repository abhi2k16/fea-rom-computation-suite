# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Crack-path adaptive refinement for phase-field fracture (item 234)."""
import numpy as np
import pytest

from fea_engine.fracture import slit_rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE, run_displacement_control
from fea_engine.phase_field_adaptive import (element_size, mark_for_damage, quads_to_tris,
                                             refine_model, run_adaptive)


def _tri_sent(n, ell, **kw):
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, n, n, (0, 0.5))
    nodes, tr = quads_to_tris(nodes, el)
    return PhaseFieldFE(nodes, tr, 210.0, 0.3, 2.7e-3, ell, model="AT2", split="spectral",
                        irreversibility="history", **kw)


def _bc(nodes):
    bot = np.flatnonzero(nodes[:, 1] < 1e-12); top = np.flatnonzero(nodes[:, 1] > 1 - 1e-12)
    return np.r_[2 * bot, 2 * bot + 1], np.zeros(2 * len(bot)), 2 * top + 1, np.ones(len(top))


def _area(m):
    X = m.nodes[m.elems]
    return 0.5 * np.sum((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1])
                        - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))


def test_quads_to_tris_preserves_area_and_orientation():
    m = _tri_sent(6, 0.2)
    assert _area(m) == pytest.approx(1.0)
    X = m.nodes[m.elems]
    cr = (X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1])
    assert np.all(cr > 0)


def test_refinement_is_conforming_and_transfers_state_exactly_for_linear_fields():
    m = _tri_sent(6, 0.2)
    xy = m.nodes
    m.d = 0.1 + 0.2 * xy[:, 0] + 0.3 * xy[:, 1]
    m.d_prev = m.d.copy()
    m.U = np.c_[1.0 + 2 * xy[:, 0], -0.5 * xy[:, 1]].ravel()
    m.H = np.arange(len(m.elems), dtype=float)[:, None] * np.ones((1, m.ng))
    marked = np.zeros(len(m.elems), bool); marked[::5] = True
    new, nel = refine_model(m, marked)
    assert nel > len(m.elems) and _area(new) == pytest.approx(1.0)
    assert np.allclose(new.d, 0.1 + 0.2 * new.nodes[:, 0] + 0.3 * new.nodes[:, 1])   # (slit nodes are on the plate faces)
    Uxy = new.U.reshape(-1, 2)
    assert np.allclose(Uxy[:, 0], 1.0 + 2 * new.nodes[:, 0]) and np.allclose(Uxy[:, 1], -0.5 * new.nodes[:, 1])
    assert set(np.unique(new.H)) <= set(np.unique(m.H))                              # inherited from parents
    # conforming: every edge is shared by at most two elements
    from collections import Counter
    cnt = Counter()
    for e in new.elems:
        for a, b in ((e[0], e[1]), (e[1], e[2]), (e[2], e[0])):
            cnt[tuple(sorted((int(a), int(b))))] += 1
    assert max(cnt.values()) <= 2


def test_marking_targets_damage_and_front_only():
    m = _tri_sent(10, 0.1)
    assert not mark_for_damage(m, 0.01).any()                         # undamaged, no seeds
    mk = mark_for_damage(m, 0.01, seeds=[(0.5, 0.5)], radius=0.15)
    cen = m.nodes[m.elems].mean(axis=1)
    assert mk.any() and np.all(np.linalg.norm(cen[mk] - 0.5, axis=1) < 0.15 + 1e-9)
    assert not mark_for_damage(m, 10.0, seeds=[(0.5, 0.5)]).any()      # everything already small enough


def test_adaptive_run_matches_fine_uniform_with_fewer_elements():
    ell = 0.12
    amps = np.r_[np.linspace(0, 4e-3, 3)[1:], np.arange(4.4e-3, 9e-3 + 1e-9, 4e-4)]
    h_t = 0.06
    ad = _tri_sent(8, ell)
    ad, hist = run_adaptive(ad, _bc, amps, h_t, seeds=[(0.5, 0.5)], d_threshold=0.3, radius=0.15)
    assert hist["refinements"] > 0 and hist["n_elements"][-1] > hist["n_elements"][0] * 0 + 128
    uni = _tri_sent(24, ell)                                              # h ~ 0.042 (longest edge 0.059 ~ h_t)
    f, fv, l, p = _bc(uni.nodes)
    ru = run_displacement_control(uni, f, l, p, amps, solver="staggered", fixed_vals=fv)
    assert not ru["failed"]
    assert hist["force"].max() == pytest.approx(ru["force"].max(), rel=0.03)
    assert hist["fracture"][-1] == pytest.approx(ru["fracture"][-1], rel=0.10)
    assert len(ad.elems) < 0.9 * len(uni.elems)
    assert element_size(ad).min() < h_t


def test_a_crack_given_as_damage_survives_refinement():
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, 20, 20, (0, 0.05))
    nodes, tr = quads_to_tris(nodes, el)
    m = PhaseFieldFE(nodes, tr, 210.0, 0.3, 2.7e-3, 0.1, irreversibility="history")
    before = m.initialize_crack((0, 0.5), (0.5, 0.5))
    m, _ = refine_model(m, mark_for_damage(m, 0.04))
    assert len(m.elems) > len(tr)
    fixed, values, load, pattern = _bc(m.nodes)
    info = m.step(np.r_[fixed, load], np.r_[values, 1e-5 * pattern])
    assert info["converged"] and m.d.max() > 0.99
    assert m.crack_surface() == pytest.approx(before, rel=0.1)


def test_default_threshold_depends_on_the_model():
    """AT2 damages loaded material slightly everywhere: 0.05 would refine the whole plate."""
    m = _tri_sent(8, 0.1)
    m.d[:] = 0.1
    assert not mark_for_damage(m, 0.05).any()
    assert mark_for_damage(m, 0.05, d_threshold=0.05).all()
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, 8, 8, (0, 0.5))
    at1 = PhaseFieldFE(*quads_to_tris(nodes, el), 210.0, 0.3, 2.7e-3, 0.1, model="AT1", irreversibility="bound")
    at1.d[:] = 0.1
    assert mark_for_damage(at1, 0.05).all()


def test_warning_when_most_of_the_mesh_is_refined():
    with pytest.warns(RuntimeWarning, match="more than half"):
        run_adaptive(_tri_sent(8, 0.12), _bc, [4e-3], 0.1, seeds=[(0.5, 0.5)], d_threshold=0.01)
