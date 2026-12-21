"""16-release panel force timing through the package call (roadmap item 218).

Wraps the bundled 'direct' point operators in ``rom_engine.cubature.EmpiricalCubature``
with state-batched point callbacks and times ``reduced_force`` on the 16 release
states (a column batch) against the example's own evaluator in ``cubature_online.py``.
Use ``cubature_release_panel.py setup.json --prepare <dir>`` first.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import cubature_online as co
from rom_engine.cubature import EmpiricalCubature


def package_force(data, K):
    r = len(K)
    ii, jj = np.triu_indices(r)
    X, Y, w = data["x"], data["y"], data["w"]
    gx, gy = data["gx"], data["gy"]
    A, B = data["A"], data["B"]
    npts = len(w)
    # Point callback: unweighted density (points, r, b); each point's local DOFs are all r coordinates.
    Af, Bf = A.reshape(3 * npts, -1), B.reshape(3 * npts, -1)

    def forces(points, U):
        q = U[0]                                          # (r, b): every point sees the same state
        x, y = X @ q, Y @ q
        s2 = (Bf @ (q[ii] * q[jj])).reshape(3, npts, -1)
        n = s2 + (Af @ q).reshape(s2.shape)
        fx = gx[:, None] * s2[0] + gy[:, None] * s2[2] + x * n[0] + y * n[2]
        fy = gy[:, None] * s2[1] + gx[:, None] * s2[2] + y * n[1] + x * n[2]
        return (X[:, :, None] * fx[:, None, :] + Y[:, :, None] * fy[:, None, :])   # (npts, r, b)

    dofs = [np.arange(r)] * npts
    cub = EmpiricalCubature(np.eye(r), dofs, None, w, elem_forces_fn=forces, state_batched=True,
                            linear_stiffness=K)
    return cub


def run(folder, output):
    d = co.load(folder / "common.npz")
    data = co.load(folder / "direct.npz")
    K = d["K"]
    own = co.evaluator("direct", data, K)
    cub = package_force(data, K)
    held = d["held"].T
    mismatch = np.linalg.norm(cub.reduced_force(held) - own(held)) / np.linalg.norm(own(held))
    single = np.linalg.norm(cub.reduced_force(held[:, 0]) - own(held[:, :1])[:, 0]) / np.linalg.norm(own(held[:, :1]))
    res = dict(package_vs_example_mismatch=float(mismatch), single_state_mismatch=float(single),
               example_single_s=co.time_force(own, d["q0"][:, :1]), example_batch16_s=co.time_force(own, d["q0"]),
               package_single_s=co.time_force(lambda q: cub.reduced_force(q[:, 0]), d["q0"][:, :1]),
               package_batch16_s=co.time_force(cub.reduced_force, d["q0"]))
    print(res)
    output.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path); p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
