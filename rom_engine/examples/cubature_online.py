# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Time condensed panel forces on the same release data and DOP853 grid.

First use cubature_release_panel.py setup.json --prepare <directory>. Run this script
once per method so memory peaks are independent. Input files are numeric
arrays generated locally by the preparation step.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def evaluator(method, data, K):
    """Evaluate a column batch of reduced states. No inverse mass here."""
    r = len(K)
    ii, jj = np.triu_indices(r)
    if method == "cubic":
        a, b, c = np.indices((r, r, r))
        i, j, k = np.where((a <= b) & (b <= c))
        F2, F3 = data["F2"], data["F3"]

        def polynomial(q):
            return K @ q + F2 @ (q[ii]*q[jj]) + F3 @ (q[i]*q[j]*q[k])

        return polynomial

    X, Y = data["x"], data["y"]
    w = data["w"][:, None]
    gx, gy = data["gx"][:, None], data["gy"][:, None]
    A, B = data["A"], data["B"]
    # Combine three stress components into a single matrix multiply, with
    # the stored layout preserved for both full and selected coefficient maps.
    order = "F" if B.flags.f_contiguous else "C"
    B = B.reshape(3*len(w), -1, order=order)
    A = A.reshape(3*len(w), -1)

    def points(q):
        x, y = X @ q, Y @ q
        stress2 = (B @ (q[ii]*q[jj])).reshape(3, len(w), -1, order=order)
        n = stress2 + (A @ q).reshape(stress2.shape)
        fx = gx*stress2[0] + gy*stress2[2] + x*n[0] + y*n[2]
        fy = gy*stress2[1] + gx*stress2[2] + y*n[1] + x*n[2]
        return K @ q + X.T @ (w*fx) + Y.T @ (w*fy)

    return points


def time_force(force, q):
    """Median of five warm sweeps at the supplied initial states."""
    force(q)
    repeats = max(1, 32//q.shape[1])
    times = []
    for _ in range(5):
        start = perf_counter()
        for i in range(repeats):
            force(q)
        times.append((perf_counter()-start)/repeats)
    return float(np.median(times))


def integrate(d, force, steps, cases):
    q0 = d["q0"][:, cases]
    r = len(q0)
    initial = np.vstack((q0, np.zeros_like(q0)))
    lam, proj = d["lam"], d["proj"]
    acceleration = -np.linalg.inv(d["mass"])

    def energy(z):
        u, v = proj @ z[:r], proj @ z[r:]
        return np.sum(v*v + lam[:len(proj), None]*u*u, axis=0)

    e0 = energy(initial)

    def guard(t, z):
        return 10 - np.max(energy(z.reshape(initial.shape))/e0)
    guard.terminal = True

    def rhs(t, z):
        q, v = z.reshape(2, r, -1)
        return np.concatenate([v.ravel(), (acceleration @ force(q)).ravel()])

    times = np.arange(steps+1)*d["dt"]
    scales = np.maximum(np.linalg.norm(q0, axis=0), 1e-8)
    atol = np.repeat([scales, scales*np.sqrt(lam[0])], r, axis=0)*1.e-10
    start = perf_counter()
    sol = solve_ivp(rhs, (0, times[-1]), initial.ravel(), method="DOP853", rtol=1.e-10,
                    atol=atol.ravel(), t_eval=times, events=guard)
    elapsed = perf_counter()-start
    if sol.status != 0:
        raise RuntimeError(sol.message)
    ii, jj = np.triu_indices(r)
    errors = {}
    for col, idx in enumerate(cases):
        q = sol.y[:q0.size].reshape(r, len(cases), -1)[:, col]
        eps = d["patch_linear"] @ q + d["patch_quad"] @ (q[ii]*q[jj])
        ref = d["refs"][idx]
        errors[f"R{idx+1}"] = float(100*np.sqrt(np.mean((eps-ref[:steps+1])**2))/np.max(np.abs(ref)))
    return dict(integration_s=elapsed, including_recovery_s=perf_counter()-start,
                evaluations=sol.nfev, steps=steps, error_pct=errors)


def run(folder, output, method, steps=1280, cases=None):
    d = load(folder / "common.npz")
    data = load(folder / (method + ".npz"))
    force = evaluator(method, data, d["K"])
    ref = d["truth" if method == "full" else "sampled"].T
    held = d["held"].T
    mismatch = np.linalg.norm(force(held) - ref)/np.linalg.norm(ref)
    if not mismatch < 1e-9:
        raise ValueError(f"force mismatch {mismatch}")
    results = dict(method=method, force_check=float(mismatch),
                   operator_MiB=sum(a.nbytes for a in data.values())/2**20,
                   single_s=time_force(force, d["q0"][:, :1]),
                   batch16_s=time_force(force, d["q0"]))
    print(results, flush=True)
    output.write_text(json.dumps(results, indent=2))
    if steps:
        ids = np.arange(16) if cases is None else np.asarray(cases)-1
        results.update(integrate(d, force, steps, ids))
        print(results, flush=True)
        output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=("full", "direct", "cubic"))
    parser.add_argument("--steps", type=int, default=1280)
    parser.add_argument("--cases", type=int, nargs="+", choices=range(1, 17))
    run(**vars(parser.parse_args()))
