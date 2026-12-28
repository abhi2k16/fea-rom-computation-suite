# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Cubature scaling study on a clamped shallow Quad4Marguerre panel. Usage: python cubature_scaling_scan.py n NS r [r ...]"""
import json, os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from fea_engine import Quad4Marguerre
from fea_engine.mesh import rectangle_mesh
from rom_engine import EmpiricalCubature, ECSW
from rom_engine.hyper_reduction import ecsw_training_matrix_batched

n = int(sys.argv[1]); NS = int(sys.argv[2]); rs = [int(a) for a in sys.argv[3:]]
mesh = rectangle_mesh(1.0, 1.0, n, n); x, y = mesh.nodes.T
coords = np.column_stack((x, y, 0.05 * 4 * x * (1 - x)))[mesh.elements]     # shallow cylindrical rise 0.05
dofs = (5 * mesh.elements[..., None] + np.arange(5)).reshape(-1, 20)
el = Quad4Marguerre(); h = 0.01
D = np.diag([1., 1., .35]) * h, np.diag([1., 1., .35]) * h**3 / 12, np.eye(2) * h * 0.35 * 5 / 6
ndof = 5 * len(x)
Ke = el.tangent_stiffness_batch(coords, np.zeros((len(dofs), 20)), D)
rho = np.diag([h, h, h, h**3 / 12, h**3 / 12])
Me = np.array([el.mass(c, rho) for c in coords])
I = np.repeat(dofs, 20, axis=1).ravel(); J = np.tile(dofs, (1, 20)).ravel()
K = sp.csr_matrix((Ke.ravel(), (I, J)), shape=(ndof, ndof)); M = sp.csr_matrix((Me.ravel(), (I, J)), shape=(ndof, ndof))
edge = (np.isclose(x, 0) | np.isclose(x, 1) | np.isclose(y, 0) | np.isclose(y, 1))
free = np.setdiff1d(np.arange(ndof), (5 * np.flatnonzero(edge)[:, None] + np.arange(5)).ravel())
lam, phi = eigsh(K[free][:, free], k=max(rs), M=M[free][:, free], sigma=0.0, which="LM")
Phi = np.zeros((ndof, max(rs))); Phi[free] = phi[:, np.argsort(lam)]
W, Kl, f, k = el.cubature_data(coords, D)
pdofs = dofs.repeat(4, axis=0)
forces = lambda ids, u: el.internal_force_batch(coords[ids], u, D)
out = {}
for r in rs:
    V = Phi[:, :r]; Ve = V[dofs]; rng = np.random.default_rng(r)
    amp = 2 * h / np.max(np.abs(V[2::5]), axis=0) / np.sqrt(r)      # max |w| of order two thicknesses overall
    S = V @ (amp[:, None] * rng.uniform(-1, 1, (r, NS * r)))
    Hq = amp * rng.uniform(-1, 1, (20, r))
    full = lambda q: np.einsum("eia,ei->a", Ve, el.internal_force_batch(coords, Ve @ q, D))
    R = np.array([full(q) for q in Hq])
    nl = np.linalg.norm(R - Hq @ (V.T @ (K @ V)).T) / np.linalg.norm(R)   # nonlinear share of the force
    Kr = np.einsum("eia,eij,ejb->ab", Ve, Kl, Ve)
    t0 = time.time(); G, _ = ecsw_training_matrix_batched(V, S, pdofs, f); tG = time.time() - t0
    if os.environ.get('QR_BENCH'):
        from cubature_qr_benchmark import benchmark
        benchmark(G, W, r, R, Hq, V, pdofs, f, k, Kr)
        continue
    m = W / W.sum(); X = (G - G[:, :1]); X = (X - (X @ m)[:, None]) * np.sqrt(m)
    s = np.linalg.svd(X, compute_uv=False); s = s / s[0]
    ranks = {f"{e:.0e}": int(np.sum(s > e)) for e in (1e-2, 1e-3, 1e-4, 1e-6)}
    row = dict(r=r, points_total=len(W), rows=G.shape[0], nonlinear_share=float(nl), integrand_rank=ranks, fits=[])
    budgets = sorted({b for b in (r, 4 * r, 16 * r) if b < G.shape[0]})

    exact = [] if os.environ.get("NOEXACT") else [("exact", dict(tol=1e-12))]
    for label, kw in exact + [(f"n_modes={b}", dict(tol=1e-12, n_modes=b)) for b in budgets]:
        t0 = time.time()
        cub = EmpiricalCubature.fit_batched(V, S, pdofs, f, k, weights=W, linear_stiffness=Kr, **kw)
        err = np.linalg.norm(np.array([cub.reduced_force(q) for q in Hq]) - R) / np.linalg.norm(R)
        row["fits"].append(dict(rule=label, points=int(cub.n_selected), error=float(err), seconds=round(time.time() - t0, 1)))
    row["ecsw"] = []
    for tol in [float(t) for t in os.environ.get('ECSW_TOLS', '1e-2,1e-4,1e-6').split(',')]:
        ec = ECSW.fit_batched(V, S, dofs, forces, tol=tol)
        erre = np.linalg.norm(np.array([ec.reduced_force(q) for q in Hq]) - R) / np.linalg.norm(R)
        row["ecsw"].append(dict(tol=tol, points=4 * int(ec.n_selected), error=float(erre)))
    out[r] = row
    print(json.dumps(row)); sys.stdout.flush()
if out:
    with open(f"scan_n{n}_ns{NS}_r{'-'.join(map(str, rs))}.json", "w") as stream:
        json.dump(out, stream, indent=1)
