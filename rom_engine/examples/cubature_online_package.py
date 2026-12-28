# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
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
    """EmpiricalCubature whose reduced force is a direct contraction (``reduced_forces_fn``): every point
    depends on all r coordinates, so the generic element-DOF path (an (points, r, batch) density and a dense
    DOF stack) is bypassed."""
    r = len(K)
    ii, jj = np.triu_indices(r)
    X, Y, w0 = data["x"], data["y"], data["w"]
    gx, gy, A, B = data["gx"], data["gy"], data["A"], data["B"]
    npts = len(w0)
    full = len(w0)
    Af, Bf = A.reshape(3 * npts, -1), B.reshape(3 * npts, -1)
    order = "F" if B.flags.f_contiguous else "C"
    Bf = B.reshape(3 * npts, -1, order=order)

    def reduced(points, weights, Q):
        if len(points) != full:                       # general selection: restrict the operators
            sel = np.concatenate([points + k * npts for k in range(3)])
            Bs, As = Bf[sel], Af[sel]
        else:
            Bs, As = Bf, Af
        Xs, Ys, gxs, gys, w = X[points], Y[points], gx[points][:, None], gy[points][:, None], weights[:, None]
        x, y = Xs @ Q, Ys @ Q
        s2 = (Bs @ (Q[ii] * Q[jj])).reshape(3, len(points), -1, order=order)
        n = s2 + (As @ Q).reshape(s2.shape)
        fx = gxs * s2[0] + gys * s2[2] + x * n[0] + y * n[2]
        fy = gys * s2[1] + gxs * s2[2] + y * n[1] + x * n[2]
        return Xs.T @ (w * fx) + Ys.T @ (w * fy)

    return EmpiricalCubature(np.eye(r), [np.arange(r)] * npts, None, w0, reduced_forces_fn=reduced,
                             linear_stiffness=K)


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
