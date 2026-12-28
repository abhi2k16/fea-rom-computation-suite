# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reselect rules using cached condensed operators from cubature_release_panel.py.

Usage: python cubature_budgets.py CACHE SETUP_JSON 449 673 785
Each output subdirectory can be passed to cubature_online.py with method direct.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from cubature_online import evaluator, load
from rom_engine.cubature import _integrand_modes, _select_points


def prepare(folder, setup, budgets):
    params = json.loads(setup.read_text())
    common = load(folder / "common.npz")
    data = load(folder / "full.npz")
    W = data["w"]
    root = np.sqrt(W/W.sum())
    K = common["K"]
    lam, modes = eigh(K, common["mass"])
    energy = params.get("energy_J")
    if energy is None:  # Older caches predate the energy field.
        from cubature_panel_model import release_energy
        energy = release_energy()
    rng = np.random.default_rng(params["seed"])
    r = len(K)
    ii, jj = np.triu_indices(r)

    def draw():
        z = rng.standard_normal(r)
        return modes @ (z/np.linalg.norm(z)*np.sqrt(3*energy/lam))

    def density(q):
        X, Y, gx, gy = (data[name] for name in ("x", "y", "gx", "gy"))
        x, y = X @ q, Y @ q
        b = (data["B"].reshape(3*len(W), -1, order="F") @ (q[ii]*q[jj])).reshape(3, -1, order="F")
        n = b + data["A"] @ q
        fx = gx*b[0] + gy*b[2] + x*n[0] + y*n[2]
        fy = gy*b[1] + gx*b[2] + y*n[1] + x*n[2]
        return (X*fx[:, None] + Y*fy[:, None]).T

    G = np.empty((params["samples"]*r, len(W)))
    for i in range(params["samples"]):
        G[i*r:(i+1)*r] = density(draw())
    held = common["held"]
    np.testing.assert_allclose([draw() for _ in held], held, rtol=1e-8, atol=1e-14)
    # Release the full stress operator during SVD to reduce peak memory.
    del data
    basis = _integrand_modes(G, root**2, None)
    del G
    data = load(folder / "full.npz")
    held_density = np.stack([density(q) for q in held])
    for count in [params["points"], *budgets]:
        if not 1 < count <= len(basis)+1:
            raise ValueError("point budget exceeds the training rank")
        J = np.vstack((basis[:count-1], root))
        start = perf_counter()
        ids, alpha, it = _select_points(J, 1.e-12, count)
        elapsed = perf_counter()-start
        w = root[ids]*alpha
        w *= W.sum()/w.sum()
        assert np.all(w > 0) and len(ids) == count
        sampled = held @ K.T + held_density[:, :, ids] @ w
        if count == params["points"]:
            # Reject differences from the original training path before
            # comparing smaller budgets with its reference result.
            original = load(folder / "direct.npz")
            np.testing.assert_allclose(data["x"][ids], original["x"], atol=1e-10)
            np.testing.assert_allclose(sampled, common["sampled"], rtol=1.e-8, atol=1.e-10)
            print("reproduced original rule", count, flush=True)
            continue
        subset = dict(x=data["x"][ids], y=data["y"][ids], w=w,
                      gx=data["gx"][ids], gy=data["gy"][ids],
                      A=data["A"][:, ids], B=np.ascontiguousarray(data["B"][:, ids]))
        fn = evaluator("direct", subset, K)
        np.testing.assert_allclose(fn(held.T), sampled.T, rtol=1.e-9, atol=1.e-10)
        dest = folder / str(count)
        dest.mkdir(exist_ok=True)
        np.savez(dest / "common.npz", **dict(common, sampled=sampled))
        np.savez(dest / "direct.npz", **subset)
        truth = common["truth"]
        error = np.linalg.norm(sampled-truth)/np.linalg.norm(truth)
        info = dict(points=count, iterations=it, selection_s=elapsed, force_error=float(error))
        (dest / "selection.json").write_text(json.dumps(info, indent=2))
        print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("setup", type=Path)
    parser.add_argument("budgets", type=int, nargs="+")
    prepare(**vars(parser.parse_args()))
