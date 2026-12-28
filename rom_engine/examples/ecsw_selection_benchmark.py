# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Compare ECSW point-selection methods on the 48 x 48 Marguerre panel (roadmap item 219).

Reports, per tolerance and method, the selected-element count, selection time and the held-out relative force error.
One machine, one basis, one snapshot set: a measurement, not a guarantee. Run with both packages installed.
"""
import time
import numpy as np

from fea_engine import Quad4Marguerre
from fea_engine.mesh import rectangle_mesh
from rom_engine import ECSW
from rom_engine.hyper_reduction import ecsw_training_matrix_batched, ecsw_weights


def main(nx=48, ny=48, modes=((1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (1, 3), (3, 2), (2, 3)), n_snap=60):
    mesh = rectangle_mesh(2., 1., nx, ny)
    x, y = mesh.nodes.T
    coords = np.column_stack((x, y, .02*x*(2 - x)))[mesh.elements]
    dofs = (5*mesh.elements[..., None] + np.arange(5)).reshape(-1, 20)
    el, D = Quad4Marguerre(), (np.diag([2., 2., .8]), np.eye(3)*.01, np.eye(2)*.1)
    V = np.zeros((5*len(x), len(modes)))
    for j, (a, b) in enumerate(modes):
        V[2::5, j] = np.sin(a*np.pi*x/2)*np.sin(b*np.pi*y)
    V /= np.linalg.norm(V, axis=0)
    r = V.shape[1]
    rng = np.random.default_rng(7)
    S = V @ (rng.uniform(-.05, .05, (r, n_snap)) / np.arange(1, r + 1)[:, None])
    held = rng.uniform(-.05, .05, (20, r)) / np.arange(1, r + 1)
    Ve = V[dofs]
    fb = lambda ids, u: el.internal_force_batch(coords[ids], u, D)
    full = lambda q: np.einsum("eia,ei->a", Ve, el.internal_force_batch(coords, Ve @ q, D))
    ref = np.array([full(q) for q in held])
    G, b = ecsw_training_matrix_batched(V, S, dofs, fb)
    print(f"{len(dofs)} elements, r={r}, {n_snap} snapshots, G {G.shape}")
    print("tol     method   elements  seconds  held-out error")
    for tol in (1e-2, 1e-4, 1e-6):
        for method in ("lh", "greedy", "qr"):
            w, info = ecsw_weights(G, b, tol=tol, method=method)
            m = ECSW(V, dofs, None, w, elem_forces_fn=fb)
            err = np.linalg.norm(np.array([m.reduced_force(q) for q in held]) - ref)/np.linalg.norm(ref)
            print(f"{tol:.0e}  {method:7s} {info['n_selected']:8d} {info['seconds']:8.2f}  {err:.2e}", flush=True)


if __name__ == "__main__":
    main()
