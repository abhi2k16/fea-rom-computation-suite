# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Benchmark both selectors on identical moment matrices from cubature_scaling_scan."""
from time import perf_counter
import tracemalloc
import numpy as np
from scipy.optimize import nnls


def reference(J, tol, cap):
    """Pre-QR selector retained for regression comparisons only."""
    rhs = np.zeros(len(J))
    rhs[-1] = 1.
    norms = np.linalg.norm(J, axis=0)
    active = []
    r = rhs
    for iteration in range(1, 5 * J.shape[1] + 1):
        score = (J.T @ r) / norms
        score[active] = -np.inf
        active.append(int(np.argmax(score)))
        A = J[:, active]
        alpha = np.linalg.lstsq(A, rhs, rcond=None)[0]
        if np.any(alpha < 0):
            alpha, _ = nnls(A, rhs)
        keep = alpha > 0
        active = [i for i, ok in zip(active, keep) if ok]
        alpha = alpha[keep]
        r = rhs - J[:, active] @ alpha
        if len(active) >= min(cap, len(J)) or np.linalg.norm(r) <= max(tol, 10*np.finfo(float).eps):
            return active, alpha, iteration
    raise RuntimeError("selection stalled")


def benchmark(G, W, r, full, Hq, V, pdofs, f, k, Kr):
    from rom_engine.cubature import _integrand_modes, _select_points, EmpiricalCubature
    mass = W / W.sum()
    modes = _integrand_modes(G, mass, None)
    for budget in (16*r, 896) if r == 32 else (16*r,):
        J = np.vstack((modes[:budget], np.sqrt(mass)))
        for select in (reference, _select_points) if budget < 896 else (_select_points,):
            start = perf_counter()
            ids, a, it = select(J, 1e-12, len(J))
            seconds = perf_counter() - start
            w = np.zeros(len(W))
            w[ids] = a * J[-1, ids]
            w *= W.sum()/w.sum()
            model = EmpiricalCubature(V, pdofs, None, w, elem_forces_fn=f, elem_tangents_fn=k,
                                      linear_stiffness=Kr)
            err = np.linalg.norm([model.reduced_force(q) - y for q, y in zip(Hq, full)])/np.linalg.norm(full)
            print(r, budget, select.__name__, seconds, len(ids), it, err, flush=True)
            if select is _select_points:
                # Separate the memory/conditioning check from the timed run.
                diag = {}
                tracemalloc.start()
                try:
                    repeat_ids, _, _ = select(J, 1e-12, len(J), diag)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                assert ids == repeat_ids
                print("QR diagnostics", diag, "condition", np.linalg.cond(J[:, ids]),
                      "peak traced MiB", peak / 2**20, flush=True)
            if select is reference:
                old = w
            elif budget < 896:
                print("different support", np.count_nonzero((old > 0) != (w > 0)),
                      "weight delta", np.linalg.norm(w-old)/np.linalg.norm(old), flush=True)
