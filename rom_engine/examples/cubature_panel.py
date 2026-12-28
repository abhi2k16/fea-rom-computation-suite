# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Compare online projected forces on a shallow panel. Run with both packages installed."""
from timeit import repeat

import numpy as np

from fea_engine import Quad4Marguerre
from fea_engine.mesh import rectangle_mesh
from rom_engine import ECSW, EmpiricalCubature


def main():
    mesh = rectangle_mesh(2., 1., 24, 12)
    x, y = mesh.nodes.T
    xyz = np.column_stack((x, y, .02*x*(2-x)))
    coords = xyz[mesh.elements]
    dofs = (5*mesh.elements[..., None] + np.arange(5)).reshape(-1, 20)
    element = Quad4Marguerre()
    D = np.diag([2., 2., .8]), np.eye(3)*.01, np.eye(2)*.1
    # Two smooth transverse shapes on a curved reference surface.
    V = np.zeros((5*len(x), 2))
    V[2::5] = np.sin(np.pi*y[:, None])*np.sin(np.pi*x[:, None]*[.5, 1.])
    Ve = V[dofs]
    rng = np.random.default_rng(42)
    S = V @ rng.uniform(-.02, .02, (2, 20))
    held_out = rng.uniform(-.02, .02, (30, 2))

    def forces(ids, u):
        return element.internal_force_batch(coords[ids], u, D)

    def full(q):
        return np.einsum("eia,ei->a", Ve, element.internal_force_batch(coords, Ve @ q, D))

    W, K, f, k = element.cubature_data(coords, D)
    Kr = np.einsum("eia,eij,ejb->ab", Ve, K, Ve)
    rule = EmpiricalCubature.fit_batched(V, S, dofs.repeat(4, axis=0), f, k,
                                         weights=W, linear_stiffness=Kr, tol=1e-11)
    ecsw = ECSW.fit_batched(V, S, dofs, forces, tol=1e-11)
    reference = np.array([full(q) for q in held_out])
    print("method       Gauss points    relative force error    microseconds/call")
    for name, count, fn in [("full", len(W), full), ("ECSW", 4*ecsw.n_selected, ecsw.reduced_force),
                            ("cubature", rule.n_selected, rule.reduced_force)]:
        def sweep():
            return np.array([fn(q) for q in held_out])

        error = np.linalg.norm(sweep() - reference)/np.linalg.norm(reference)
        us = min(repeat(sweep, number=3, repeat=5))*1e6/(3*len(held_out))
        print(f"{name:10s} {count:10d} {error:24.3e} {us:18.1f}")


if __name__ == "__main__":
    main()
