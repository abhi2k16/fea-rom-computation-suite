# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""3-D cohesive interface, item 256: law, cutting a mesh, patch tests, agreement with the 2-D element."""
import numpy as np
import pytest

from fea_engine.cohesive_3d import CohesiveLaw3D, CrackedLaminateFE3D, DelaminationFE3D, split_interface
from fea_engine.elements.cohesive import Cohesive2D
from fea_engine.materials.cohesive_laws import BilinearCohesiveLaw
from fea_engine.mesh import Mesh, box_mesh, extrude_mesh, rectangle_mesh_from_partitions
from fea_engine.phase_field import PhaseFieldFE
from fea_engine.phase_field_3d import PhaseFieldFE3D

E, NU = 135e3, 0.3
P = dict(K=1e5, t_n=30.0, t_s=50.0, G_Ic=0.3, G_IIc=0.9, eta=1.8)
LAW = CohesiveLaw3D(**P, residual=0.0)
TETS = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]


@pytest.mark.parametrize("direction", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0.6, -0.8), (1, 1, 0), (1, 0.5, -1.0)])
def test_strength_and_toughness_in_every_direction(direction):
    n = np.array(direction, float) / np.linalg.norm(direction)
    x = np.linspace(0, 0.08, 40001)
    t = LAW.update(x[:, None] * n, LAW.virgin(len(x)))[0] @ n                          # every point loaded once: the same curve
    B = n[1] ** 2 + n[2] ** 2
    peak = 1 / np.sqrt((1 - B) / P["t_n"] ** 2 + B / P["t_s"] ** 2)
    assert t.max() == pytest.approx(peak, rel=1e-3)
    assert np.trapezoid(t, x) == pytest.approx(P["G_Ic"] + (P["G_IIc"] - P["G_Ic"]) * B ** P["eta"], rel=1e-4)


def test_same_as_the_2d_law_on_a_path_with_unloading_and_changing_mode():
    old, law = BilinearCohesiveLaw(**P, propagation="bk", viscosity=0.3), CohesiveLaw3D(**P, residual=0.0, viscosity=0.3)
    t = np.linspace(0, 1, 120)
    path = np.c_[0.02 * t * np.cos(9 * t), 0.03 * np.sin(5 * t)]                            # opening, sliding
    s2, s3, c, d = old.init_state(), law.virgin(1), 0.6, 0.8
    for dn, ds in path:
        T2, s2 = old.traction((ds, dn), s2, commit=True)
        T3, _, s3 = law.update(np.array([[dn, c * ds, d * ds]]), s3)
        assert T3[0, 0] == pytest.approx(T2[1], abs=1e-9) and T3[0, 1:] == pytest.approx([c * T2[0], d * T2[0]], abs=1e-9)
    assert s3[5][0] == pytest.approx(s2["G"], rel=1e-9) and 0.1 < s3[1][0]


@pytest.mark.parametrize("viscosity", [0.0, 0.5])
def test_consistent_tangent(viscosity):
    law, r = CohesiveLaw3D(**P, viscosity=viscosity), np.random.default_rng(0)
    s = law.update(r.normal(size=(400, 3)) * 0.004, law.virgin(400))[2]
    d, h = r.normal(size=(400, 3)) * 0.008, 1e-9
    C = law.update(d, s)[1]
    fd = np.stack([(law.update(d + h * e, s)[0] - law.update(d - h * e, s)[0]) / (2 * h) for e in np.eye(3)], axis=2)
    assert np.quantile(abs(fd - C).max(axis=(1, 2)), 0.98) < 1e-4 * P["K"]                 # a kink may fall inside the difference


def block(kind="hex", n=(4, 3, 2), region=None):
    m = box_mesh(4.0, 3.0, 2.0, *n)
    el = m.elements if kind == "hex" else m.elements[:, TETS].reshape(-1, 4)
    return split_interface(m.nodes, el, m.nodes[el].mean(axis=1)[:, 2] > 1.0, region)


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_cutting_a_mesh(kind):
    x, el, minus, plus = block(kind)
    assert len(x) == 5 * 4 * 3 + 20 and len(minus) == (12 if kind == "hex" else 24)
    assert (x[minus] == x[plus]).all() and not np.intersect1d(minus, plus).size
    f = DelaminationFE3D(x, el, minus, plus, LAW, E, NU)
    assert f.weight.sum() == pytest.approx(12.0) and f.frame[:, 0] == pytest.approx(np.tile([0, 0, 1.0], (len(f.frame), 1)))
    x2, _, a, b = block(kind, region=lambda c: c[:, 0] < 2)                                   # half of the plane: the edge stays together
    assert len(x2) == 60 + 8 and (a == b).any() and not (a == b).all()


@pytest.mark.parametrize("kind", ["hex", "tet"])
@pytest.mark.parametrize("move", [(0, 0, 1.0), (1.0, 0, 0), (0.6, -0.8, 0), (0.5, 0.3, 0.6)])
def test_two_blocks_pulled_apart(kind, move):
    """All nodes of both blocks follow a rigid motion: force = traction x area, energy = toughness x area."""
    x, el, minus, plus = block(kind)
    f = DelaminationFE3D(x, el, minus, plus, LAW, E, NU)
    top = np.zeros(len(x), bool)
    top[el[x[el].mean(axis=1)[:, 2] > 1.0]] = True
    n = np.array(move) / np.linalg.norm(move)
    W, last, peak = 0.0, 0.0, 0.0
    d = np.linspace(0, 0.07, 141)
    for a, b in zip(d[:-1], d[1:]):
        f.step(np.arange(f.n), (top[:, None] * b * n).ravel())
        now = float(f.reaction.reshape(-1, 3)[top].sum(axis=0) @ n)
        W, last, peak = W + 0.5 * (last + now) * (b - a), now, max(peak, now)
    B = n[0] ** 2 + n[1] ** 2
    assert W == pytest.approx(12 * (P["G_Ic"] + (P["G_IIc"] - P["G_Ic"]) * B ** P["eta"]), rel=0.02)
    assert f.dissipated() == pytest.approx(W, rel=1e-6) and f.cracked_area() == pytest.approx(12.0)
    f.step(np.arange(f.n), (top[:, None] * np.array([0, 0, -1e-3])).ravel())                    # pressed together again
    assert f.reaction.reshape(-1, 3)[top, 2].sum() == pytest.approx(-1e-3 * P["K"] * 12)


def dcb(width_elements=1, limit=60000):
    """Short double cantilever beam, opened at x = 0, clamped at x = L; plane strain if one element wide."""
    m = box_mesh(20.0, width_elements * 1.0, 2.0, 40, width_elements, 4)
    x, el, minus, plus = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > 1.0)
    law = CohesiveLaw3D(1e5, 20.0, 20.0, 0.3, 0.3, eta=1.0, viscosity=0.02)
    return x, el, minus, plus, DelaminationFE3D(x, el, minus, plus, law, E, NU, cracked=x[minus].mean(axis=1)[:, 0] < 8.0, direct_limit=limit, incompatible=False)


def loads(x, minus, plus):
    end = x[:, 0] > 20 - 1e-9
    lo, up = (np.unique(s[x[s][:, :, 0] < 1e-9]) for s in (minus, plus))
    pd = np.r_[3 * np.flatnonzero(end), 3 * np.flatnonzero(end) + 2, 3 * np.arange(len(x)) + 1, 3 * lo + 2, 3 * up + 2]
    return pd, up, lambda v: np.r_[np.zeros(2 * end.sum() + len(x)), np.full(len(lo), -v / 2), np.full(len(up), v / 2)]


def test_plane_strain_strip_is_in_equilibrium_in_2d_too():
    """Each solution of the 3-D strip, inserted in a 2-D model with ``Cohesive2D``, gives zero forces at the free nodes."""
    x, el, minus, plus, f = dcb()
    pd, up, val = loads(x, minus, plus)
    front = np.flatnonzero(x[:, 1] < 1e-9)
    new = np.full(len(x), -1)
    new[front] = np.arange(len(front))
    m2 = PhaseFieldFE(x[front][:, [0, 2]], new[el[:, [0, 1, 5, 4]]], E, NU, 1.0, 1.0, split="none", k=0.0)
    law2 = BilinearCohesiveLaw(1e5, 20.0, 20.0, 0.3, 0.3, viscosity=0.02, residual_stiffness=1e-12)
    pairs = []
    for a, b in zip(minus, plus):
        k = [i for i in range(4) if x[a[i], 1] < 1e-9]
        k.sort(key=lambda i: x[a[i], 0])
        pairs.append([new[a[k[0]]], new[a[k[1]]], new[b[k[0]]], new[b[k[1]]]])
    open_ = x[minus].mean(axis=1)[:, 0] < 8.0
    fresh = law2.init_state()
    broken = {**fresh, "d_max": 0.06, "D": 1 - 1e-12, "Dv": 1 - 1e-12}
    states = [{"pts": [dict(broken if o else fresh) for _ in range(2)]} for o in open_]
    fixed2 = np.r_[[2 * new[p // 3] + (p % 3 == 2) for p in pd if p % 3 != 1 and new[p // 3] >= 0]]
    peak = 0.0
    for v in np.linspace(0.02, 0.7, 35):
        f.step(pd, val(v), tol=1e-9)
        U = f.U.reshape(-1, 3)
        assert abs(U[:, 1]).max() == 0
        u2 = U[front][:, [0, 2]].ravel()
        r = m2.assemble_u(u2, np.zeros(m2.nn), want_K=False)
        scale = abs(r).max()
        for i, c in enumerate(pairs):
            q = np.ravel([[2 * j, 2 * j + 1] for j in c])
            r[q] += Cohesive2D().internal_force(m2.nodes[c], u2[q], law2, state=states[i])
            states[i] = Cohesive2D().commit_state(m2.nodes[c], u2[q], law2, states[i])
        r[np.asarray(fixed2, int)] = 0
        assert abs(r).max() < 1e-6 * scale
        peak = max(peak, f.reaction[3 * up + 2].sum())
    assert f.reaction[3 * up + 2].sum() < 0.85 * peak and f.cracked_area() > 9.0                   # the crack has grown
    assert f.factorizations <= 6


def test_iterative_solver_without_factorization_gives_the_same():
    R = []
    for limit in (60000, 0):
        x, el, minus, plus, f = dcb(limit=limit)
        pd, up, val = loads(x, minus, plus)
        for v in np.linspace(0.05, 0.3, 6):
            f.step(pd, val(v), tol=1e-7)
        R.append(f.reaction[3 * up + 2].sum())
    assert R[0] == pytest.approx(R[1], rel=1e-4)


def test_bricks_with_incompatible_modes_bend_correctly_and_pass_the_patch_test():
    """Cantilever with long elements; and a linear field on a distorted mesh gives no forces inside."""
    m = box_mesh(20.0, 1.0, 2.0, 10, 1, 2)
    x, el, a, b = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > 1.0)
    stiff = CohesiveLaw3D(1e8, 1e4, 1e4, 1e4, 1e4)
    F = []
    for modes in (False, True):
        f = DelaminationFE3D(x, el, a, b, stiff, E, 0.0, incompatible=modes)
        root, tip = np.flatnonzero(x[:, 0] < 1e-9), np.flatnonzero(x[:, 0] > 20 - 1e-9)
        f.step(np.r_[(3 * root[:, None] + np.arange(3)).ravel(), 3 * tip + 2], np.r_[np.zeros(3 * len(root)), np.full(len(tip), 0.1)])
        F.append(f.reaction[3 * tip + 2].sum() / (0.1 / (20.0 ** 3 / (3 * E * 8 / 12) + 20.0 / (5 / 6 * E / 2 * 2))))
    assert F[1] == pytest.approx(1.0, abs=0.01) and F[0] > 1.4
    r = np.random.default_rng(0)
    m = box_mesh(3.0, 3.0, 3.0, 3, 3, 3)
    y = m.nodes + 0.2 * r.uniform(-1, 1, m.nodes.shape) * ((m.nodes > 0.1) & (m.nodes < 2.9)).all(axis=1)[:, None]
    x, el, a, b = split_interface(y, m.elements, np.arange(27) == 26, None)
    f = DelaminationFE3D(x, el, a, b, stiff, E, NU)
    inner = np.flatnonzero(((x > 0.1) & (x < 2.9)).all(axis=1))
    once = inner[[not np.isin(i, np.r_[a.ravel(), b.ravel()]) for i in inner]]
    f_int = (f.K @ (x @ r.normal(size=(3, 3)).T).ravel()).reshape(-1, 3)
    assert abs(f_int[once]).max() < 1e-10 * abs(f_int).max() and len(once) >= 6


def test_circular_delamination_grows_at_the_closed_form_load():
    """Quarter of a clamped plate: P = pi sqrt(32 D G / 3) whatever the radius (examples/delamination_3d, finer there: 3% low)."""
    t, G, Em = 3.0, 0.8, 70e3
    m = box_mesh(24.0, 24.0, t, 16, 16, 2)
    x, el, minus, plus = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > t / 2)
    f = DelaminationFE3D(x, el, minus, plus, CohesiveLaw3D(1e5, 50, 50, G, G, viscosity=0.001), Em, NU,
                         cracked=np.hypot(*x[minus].mean(axis=1)[:, :2].T) < 9)
    edge = np.flatnonzero((x[:, :2] > 24 - 1e-9).any(axis=1))
    sx, sy = (np.setdiff1d(np.flatnonzero(x[:, k] < 1e-9), edge) for k in (0, 1))
    push = np.flatnonzero((x[:, 2] > t - 1e-9) & (np.hypot(x[:, 0], x[:, 1]) < 1e-9))
    pd = np.r_[(3 * edge[:, None] + np.arange(3)).ravel(), 3 * sx, 3 * sy + 1, 3 * push + 2]
    P, A = [], []
    for w in np.linspace(0.1, 0.9, 9):
        f.step(pd, np.r_[np.zeros(len(pd) - 1), -w])
        P.append(-4 * f.reaction[3 * push + 2].sum())
        A.append(f.cracked_area())
    assert max(P) == pytest.approx(np.pi * np.sqrt(8 * Em * t ** 3 * G / (9 * (1 - NU ** 2))), rel=0.10) and A[-1] > 1.5 * A[0]


def test_a_front_that_breaks_at_once_is_passed_as_a_jump():
    """One element wide, so that a whole row breaks together; the load stays near beam theory."""
    m = box_mesh(40.0, 1.0, 3.0, 80, 1, 2)
    x, el, minus, plus = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > 1.5)
    law = CohesiveLaw3D(1e5, 45, 45, 0.28, 0.28, eta=1.0)
    f = DelaminationFE3D(x, el, minus, plus, law, 70e3, 0.0, cracked=x[minus].mean(axis=1)[:, 0] < 20)
    end = np.flatnonzero(x[:, 0] > 40 - 1e-9)
    lo, up = (np.unique(s[x[s][:, :, 0] < 1e-9]) for s in (minus, plus))
    pd, last = np.r_[(3 * end[:, None] + np.arange(3)).ravel(), 3 * lo + 2, 3 * up + 2], f.dissipated()
    for v in np.linspace(0.2, 3.0, 15):
        f.step(pd, np.r_[np.zeros(3 * len(end)), np.full(len(lo), -v / 2), np.full(len(up), v / 2)])
        assert f.dissipated() >= last - 1e-9
        last = f.dissipated()
    a = (3 * 70e3 * 1.5 ** 3 * v ** 2 / (16 * 0.28)) ** 0.25
    assert f.jumped >= 1 and f.law is law and f.reaction[3 * up + 2].sum() == pytest.approx(v * 70e3 * 1.5 ** 3 / (8 * a ** 3), rel=0.15)


def test_plies_of_different_direction():
    x, el, minus, plus = block()
    C = np.stack([np.diag([3.0, 2, 1, 1, 1, 1]) * 1e4, np.diag([1.0, 2, 3, 1, 1, 1]) * 1e4])
    ph = (x[el].mean(axis=1)[:, 2] > 1).astype(int)
    a = DelaminationFE3D(x, el, minus, plus, LAW, C=C, phase=ph).solid
    for k in (0, 1):
        one = DelaminationFE3D(x, el, minus, plus, LAW, C=C[k]).solid
        U = np.zeros((len(x), 3))
        U[np.unique(el[ph == k])] = np.random.default_rng(k).normal(size=(len(np.unique(el[ph == k])), 3))
        assert a.elastic_energy(U.ravel()) == pytest.approx(one.elastic_energy(U.ravel()))
    with pytest.raises(ValueError, match="phase"):
        DelaminationFE3D(x, el, minus, plus, LAW, C=C)


def test_wrong_input_is_refused():
    with pytest.raises(ValueError):
        CohesiveLaw3D(1e5, 30, 50, -0.3, 0.9)
    with pytest.raises(ValueError, match="toughness"):
        CohesiveLaw3D(1e2, 30, 50, 0.3, 0.9)
    m = box_mesh(1, 1, 1, 1, 1, 2)
    with pytest.raises(ValueError, match="no face"):
        split_interface(m.nodes, m.elements, [True, True])


# ------------------------------------------------------------------------------------------------- item 258: ply cracks that meet an interface
def pulled_strip(**kw):
    """One element thick, plane strain; x = load, y = direction of the ply crack, interface at y = 0.6."""
    m = box_mesh(1.5, 1.2, 0.05, 15, 12, 1)
    x, el, lo, up = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 1] > 0.6)
    end = np.flatnonzero(x[:, 0] > 1.5 - 1e-9)
    return x, el, lo, up, end


def test_without_cracks_it_is_the_delamination_model():
    x, el, lo, up, end = pulled_strip()
    law = CohesiveLaw3D(3e3, 0.05, 0.05, 2e-4, 2e-4, viscosity=1e-3)
    left = np.flatnonzero(x[:, 0] < 1e-9)
    low = np.zeros(len(x), bool)
    low[el[x[el].mean(axis=1)[:, 1] < 0.6]] = True
    held = np.unique(np.r_[3 * left[~low[left]], 3 * end, 3 * np.arange(len(x)) + 2, 3 * end[x[end, 1] < 1e-9] + 1])
    a = DelaminationFE3D(x, el, lo, up, law, 70.0, 0.3, incompatible=False)
    b = CrackedLaminateFE3D(x, el, lo, up, law, 70.0, 0.3, Gc=1e3, ell=0.2, model="AT1", k=0.0)
    for v in np.linspace(1e-3, 6e-3, 6):
        val = np.where(np.isin(held, 3 * end), v, 0.0)
        a.step(held, val)
        info = b.step(held, val)
        assert info["converged"] and b.d.max() < 1e-9 and b.U == pytest.approx(a.U, abs=1e-6 * v)
    assert b.damage.max() > 0.99 and b.damage == pytest.approx(a.damage, abs=1e-4)


def test_with_a_strong_interface_it_is_the_phase_field_model():
    x, el, lo, up, end = pulled_strip()
    m = box_mesh(1.5, 1.2, 0.05, 15, 12, 1)
    top = CohesiveLaw3D(1e6, 1e3, 1e3, 1e3, 1e3)
    a = PhaseFieldFE3D(m.nodes, m.elements, 70.0, 0.3, Gc=1e-3, ell=0.2, model="AT2", irreversibility="bound")
    b = CrackedLaminateFE3D(x, el, lo, up, top, 70.0, 0.3, Gc=1e-3, ell=0.2, model="AT2")
    b.solid._edge = None
    F = []
    for q, y in ((a, m.nodes), (b, x)):
        q.initialize_crack((y[:, 0] < 1e-9) & (y[:, 1] < 0.21))
        far = np.flatnonzero(y[:, 0] > 1.5 - 1e-9)
        held = np.unique(np.r_[3 * np.flatnonzero((y[:, 0] < 1e-9) & (y[:, 1] > 0.21)), 3 * far, 3 * np.arange(len(y)) + 2, 3 * far[y[far, 1] < 1e-9] + 1])
        info = q.step(held, np.where(np.isin(held, 3 * far), 3e-3, 0.0))
        F.append((info["reaction"] if "reaction" in info else q.reaction)[3 * far].sum())
    assert F[1] == pytest.approx(F[0], rel=5e-3)


def test_a_crack_along_the_interface_costs_the_full_toughness():
    """Damage 1 on the lower face: with the correction the energy is that of a whole crack, without it half."""
    m = box_mesh(1.0, 1.0, 4.0, 1, 1, 80)
    x, el, lo, up = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > 2.0)
    p = CrackedLaminateFE3D(x, el, lo, up, CohesiveLaw3D(1e5, 1, 1, 1, 1), 1.0, 0.0, Gc=1.0, ell=0.2, model="AT2")
    p.initialize_crack(np.unique(lo))
    assert p.solid.fracture_energy() == pytest.approx(1.0, rel=0.02) and p.solid.crack_surface() == pytest.approx(0.5, rel=0.02)


@pytest.mark.parametrize("ratio,through", [(0.1, False), (1.0, True)])
def test_a_ply_crack_turns_at_a_weak_interface_and_passes_a_strong_one(ratio, through):
    xs, zs = np.r_[np.arange(0, 0.33, 0.04), 0.5, 0.75, 1.1, 1.5], np.r_[np.arange(0, 0.81, 0.04), 1.0, 1.2]
    f = rectangle_mesh_from_partitions(xs, zs)
    m = extrude_mesh(Mesh(f.nodes, f.elements, 2), 0.04, 1)
    x, el, lo, up = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 1] > 0.6)
    p = CrackedLaminateFE3D(x, el, lo, up, CohesiveLaw3D(3e3, 0.1, 0.1, ratio * 1e-3, ratio * 1e-3, eta=1.0, viscosity=1e-3), 70.0, 0.3, Gc=1e-3, ell=0.08, model="AT1")
    left, end = x[:, 0] < 1e-9, x[:, 0] > 1.5 - 1e-9
    start = p.initialize_crack(left & (x[:, 1] < 0.29))
    held = np.unique(np.r_[3 * np.flatnonzero(left & (x[:, 1] > 0.29)), 3 * np.flatnonzero(end), 3 * np.arange(len(x)) + 2, 3 * np.flatnonzero(end & (x[:, 1] < 1e-9)) + 1])
    first = p.energies()["cracks"]
    for v in np.r_[2e-3, 4e-3, np.arange(4.5e-3, 8e-3, 5e-4)]:
        info = p.step(held, np.where(np.isin(held, 3 * np.flatnonzero(end)), v, 0.0), max_iter=20)
        while not info["converged"]:                                               # continued with the same values
            info = p.step(held, np.where(np.isin(held, 3 * np.flatnonzero(end)), v, 0.0), max_iter=20)
        kept = info["elastic"] + info["cracks"] - first + info["delamination"]
        assert kept <= info["work"] * 1.01
        if p.cracked_area() > 0.2 * 0.04 or (p.d[left & (x[:, 1] > 0.7)] > 0.95).any():
            break
    assert (p.d[left & (x[:, 1] > 0.7)] > 0.95).any() == through and (p.cracked_area() > 0.2 * 0.04) != through and start > 0


def test_broken_means_no_load():
    """The damage of a stiff interface exceeds 0.99 long before it breaks; ``broken`` and ``cracked_area`` count only points without load."""
    x, el, minus, plus = block("hex")
    law = CohesiveLaw3D(1e6, 30.0, 30.0, 0.3, 0.3, eta=1.0)                                            # breaks at 0.02
    f = DelaminationFE3D(x, el, minus, plus, law, E, NU)
    top = np.isin(np.arange(len(x)), el[x[el].mean(axis=1)[:, 2] > 1.0])
    for v, area in ((0.01, 0.0), (0.0199, 0.0), (0.0201, 12.0)):
        f.step(np.arange(f.n), (top[:, None] * np.array([0, 0, v])).ravel())
        assert f.damage.min() > 0.99 and f.cracked_area(0.99) == pytest.approx(12.0) and f.cracked_area() == pytest.approx(area)
    assert f.broken.all()


def test_a_broken_interface_does_not_pull():
    """Default values, very stiff interface, wide open: the force left is below a millionth of the strength."""
    x, el, minus, plus = block("hex")
    law = CohesiveLaw3D(1e6, 30.0, 30.0, 0.3, 0.3, eta=1.0)
    f = DelaminationFE3D(x, el, minus, plus, law, E, NU, cracked=np.ones(len(minus), bool))
    top = np.isin(np.arange(len(x)), el[x[el].mean(axis=1)[:, 2] > 1.0])
    f.step(np.arange(f.n), (top[:, None] * np.array([0, 0, 5.0])).ravel())
    assert abs(f.reaction.reshape(-1, 3)[top, 2].sum()) < 1e-6 * 30.0 * 12 and f.cracked_area() == pytest.approx(12.0)
