"""Exploratory 48x48 release check. Pass the sibling panel-problem directory.

Use the existing ranked16 transverse basis and static in-plane condensation.
Fit nonlinear transverse force densities only, retaining exact linear terms.
No release or reference data enter the fit. Writes only the named report.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp

from rom_engine.cubature import _integrand_modes, _select_points


def run(folder, output, points, samples, seed, prepare=None):
    sys.path.insert(0, str(folder.resolve() / "panel"))
    import check_transient as ct
    import explore_cubic as ec
    import panel_cases as pc
    import rule_panel as rp

    start = perf_counter()
    p, cm = ec.basis("ranked16")
    asm = p.asm
    r = cm.T.shape[1]
    assert r == 56 and len(asm.coords) == 48**2
    mass = np.eye(r) + cm.M_inplane
    lam, modes = eigh(cm.K_red, mass)
    grad, area, rise, _ = asm.el._batch_geometry(asm.coords, *ct.D[1:])
    W = area.ravel()
    full = np.zeros((asm.n, r))
    full[p.f[cm.it]] = cm.T
    full[p.f[cm.ia]] = -cm.Kaa.solve(p.K[cm.ia][:, cm.it] @ cm.T)

    def gradients(u):
        return np.einsum("egia,ear->iegr", grad, u).reshape(2, len(W), -1)

    X, Y = gradients(full[asm.dofs[:, 2::5]])
    gx, gy = rise.reshape(-1, 2).T
    patch = np.repeat([ct.inside(c, p.s, ct.STR) for c in p.s.mesh.elements], 4)
    avg = W[patch] / W[patch].sum()
    curvature = gradients(full[asm.dofs[:, 4::5]])[1]
    ux, uy = gradients(full[asm.dofs[:, 0::5]])
    vx, vy = gradients(full[asm.dofs[:, 1::5]])
    linear = np.stack((ux + gx[:, None]*X, vy + gy[:, None]*Y,
                       uy + vx + gx[:, None]*Y + gy[:, None]*X))
    patch_linear = avg @ (linear[1, patch] - .5*ct.H*curvature[patch])
    stress = np.einsum("ij,jpk->ipk", ct.D[0], linear)

    def quadratic(q):
        # In-plane displacement is exactly quadratic plus linear in q.
        u = p.full(cm.field(q)) - full @ q
        du, dv = (gradients(u[asm.dofs[:, i::5], None])[:, :, 0] for i in (0, 1))
        x, y = X @ q, Y @ q
        return np.array([du[0] + .5*x*x, dv[1] + .5*y*y, du[1] + dv[0] + x*y])

    def density(q):
        B = ct.D[0] @ quadratic(q)
        N = B + stress @ q
        x, y = X @ q, Y @ q
        fx = gx*B[0] + gy*B[2] + x*N[0] + y*N[2]
        fy = gy*B[1] + gx*B[2] + y*N[1] + x*N[2]
        return (X*fx[:, None] + Y*fy[:, None]).T

    rng = np.random.default_rng(seed)
    def draw():
        z = rng.standard_normal(r)
        return modes @ (z / np.linalg.norm(z) * np.sqrt(3*rp.e0()/lam))

    print("training", r, len(W), samples, flush=True)
    training_start = perf_counter()
    G = np.empty((r*samples, len(W)))
    for i in range(samples):
        G[i*r:(i+1)*r] = density(draw())
    root = np.sqrt(W / W.sum())
    basis = _integrand_modes(G, root**2, None)
    if len(basis) < points-1:
        raise ValueError("insufficient training rank")
    J = np.vstack((basis[:points-1], root))
    del basis, G
    t = perf_counter()
    selected, alpha, it = _select_points(J, 1e-12, points)
    fit_end = perf_counter()
    selection = fit_end - t
    w = root[selected]*alpha
    w *= W.sum()/w.sum()
    print("selection", len(w), it, selection, flush=True)
    assert np.all(w > 0)
    held = np.array([draw() for _ in range(20)])
    truth = np.array([cm.force(q) for q in held])
    exact = np.array([cm.K_red @ q + density(q) @ W for q in held])
    relative = lambda a, b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
    assert relative(exact, truth) < 1e-9
    sampled = np.array([cm.K_red @ q + density(q)[:, selected] @ w for q in held])
    print("held out", relative(sampled, truth), flush=True)

    # Offline polynomial assembly. Recover quadratic stress coefficients by
    # polarization, then contract with the selected transverse test gradients.
    assembly_start = perf_counter()
    ii, jj = np.triu_indices(r)
    unit = np.eye(r)*1.e-5
    def coefficients(q):
        strain = quadratic(q)/1.e-10
        return np.r_[(ct.D[0] @ strain[:, selected]).ravel(), avg @ strain[1, patch]]

    diag = np.array([coefficients(q) for q in unit])
    coeff = np.array([diag[i] if i == j else coefficients(unit[i]+unit[j])-diag[i]-diag[j]
                      for i, j in zip(ii, jj)])
    patch_quad = coeff[:, -1]
    B = coeff[:, :-1].reshape(len(ii), 3, -1).transpose(1, 2, 0)
    assembly_end = perf_counter()
    x, y = X[selected], Y[selected]
    wx, wy = x.T*w, y.T*w
    A = stress[:, selected]
    F2 = ((wx*gx[selected]) @ B[0] + (wy*gy[selected]) @ B[1]
          + (wx*gy[selected] + wy*gx[selected]) @ B[2])
    def products(a, b):
        return a[:, ii]*b[:, jj] + a[:, jj]*b[:, ii]*(ii != jj)

    F2 += wx @ (products(x, A[0]) + products(y, A[2]))
    F2 += wy @ (products(y, A[1]) + products(x, A[2]))
    # Group identical cubic monomials, irrespective of index order.
    a, b, c = np.indices((r, r, r))
    i3, j3, k3 = np.where((a <= b) & (b <= c))
    lookup = np.empty_like(a)
    lookup[i3, j3, k3] = np.arange(len(i3))
    F3 = np.zeros((r, len(i3)))
    for i in range(r):
        part = (wx*x[:, i]) @ B[0] + (wy*y[:, i]) @ B[1]
        part += (wx*y[:, i] + wy*x[:, i]) @ B[2]
        F3[:, lookup[tuple(np.sort([np.full_like(ii, i), ii, jj], axis=0))]] += part

    poly_end = perf_counter()

    def force(q):
        return cm.K_red @ q + F2 @ (q[ii]*q[jj]) + F3 @ (q[i3]*q[j3]*q[k3])

    poly_error = relative(np.array([force(q) for q in held]), sampled)
    assert poly_error < 1e-9, poly_error
    print("polynomial verified", poly_error, perf_counter()-start, flush=True)
    report = dict(points=len(w), iterations=it, selection_s=selection, samples=samples, seed=seed,
                  force_error=relative(sampled, truth), nonlinear_error=relative(sampled-held@cm.K_red.T,
                  truth-held@cm.K_red.T), density_check=relative(exact, truth), poly_check=poly_error,
                  volume_error=float(abs(w.sum()/W.sum()-1)), cases={})
    if prepare is None:
        output.write_text(json.dumps(report, indent=2))

    states, _ = pc.load("fresh")
    keys = [f"R{i}" for i in range(1, 17)]
    q0 = cm.T.T @ (cm.Mtt @ np.stack([states[key][p.f][cm.it] for key in keys], axis=1))
    if prepare is not None:
        # Save only numeric inputs. The timing process never needs to import
        # the external project, build the basis or evaluate a reference solve.
        prepare.mkdir(parents=True, exist_ok=True)
        refs = []
        for key in keys:
            with np.load(ct.OUT / "fresh" / "reference" / f"ref_{key}_k4.npz") as ref:
                np.testing.assert_allclose(ref["t"], np.arange(1281)*ct.OUTPUT_STEP, atol=1e-12)
                refs.append(ref["strain"][:, 1])
        np.savez(prepare / "common.npz", mass=mass, K=cm.K_red, lam=lam, q0=q0,
                 proj=modes[:, :rp.M_RET].T @ mass, refs=refs, dt=ct.OUTPUT_STEP,
                 patch_linear=patch_linear, patch_quad=patch_quad, held=held,
                 truth=truth, sampled=sampled)
        np.savez(prepare / "direct.npz", x=x, y=y, gx=gx[selected], gy=gy[selected],
                 w=w, A=A, B=np.ascontiguousarray(B))
        np.savez(prepare / "cubic.npz", F2=F2, F3=F3)
        report.update(shared_setup_s=training_start-start, fit_s=fit_end-training_start,
                      selected_stress_s=assembly_end-assembly_start,
                      polynomial_extra_s=poly_end-assembly_end)
        output.write_text(json.dumps(report, indent=2))
        print("prepared direct and cubic", report, flush=True)
        # Build the same quadratic stress representation at all points.
        # Fill one column at a time to avoid a second full-size copy.
        t = perf_counter()
        def all_stress(q):
            return ct.D[0] @ (quadratic(q)/1.e-10)
        all_diag = np.array([all_stress(q) for q in unit])
        all_B = np.empty((3, len(W), len(ii)), order="F")
        for col, (i, j) in enumerate(zip(ii, jj)):
            all_B[:, :, col] = (all_diag[i] if i == j else
                                all_stress(unit[i]+unit[j])-all_diag[i]-all_diag[j])
        report["full_stress_s"] = perf_counter()-t
        np.testing.assert_allclose(all_B[:, selected], B, rtol=1.e-10, atol=1.e-6)
        np.savez(prepare / "full.npz", x=X, y=Y, gx=gx, gy=gy, w=W, A=stress, B=all_B)
        output.write_text(json.dumps(report, indent=2))
        print("prepared full", report["full_stress_s"], flush=True)
        return

    # Integrate columns together on a common adaptive grid. Use separate
    # absolute scales for each release and test each retained-mode guard.
    acceleration = -np.linalg.inv(mass)
    L, P, C = (acceleration @ term for term in (cm.K_red, F2, F3))
    initial = np.vstack([q0, np.zeros_like(q0)])
    proj = modes[:, :rp.M_RET].T @ mass
    def energy(z):
        u, v = proj @ z[:r], proj @ z[r:]
        return np.sum(v*v + lam[:rp.M_RET, None]*u*u, axis=0)

    e0 = energy(initial)
    def guard(t, z):
        return 10 - np.max(energy(z.reshape(initial.shape))/e0)
    guard.terminal = True

    def rhs(t, z):
        q, v = z.reshape(initial.shape).reshape(2, r, -1)
        f = L @ q + P @ (q[ii]*q[jj]) + C @ (q[i3]*q[j3]*q[k3])
        return np.concatenate([v.ravel(), f.ravel()])

    times = np.arange(1281)*ct.OUTPUT_STEP
    scales = np.maximum(np.linalg.norm(q0, axis=0), 1e-8)
    atol = np.repeat([scales, scales*np.sqrt(lam[0])], r, axis=0)*1.e-10
    print("integrating", len(keys), flush=True)
    sol = solve_ivp(rhs, (0, times[-1]), initial.ravel(), method="DOP853", rtol=1.e-10,
                    atol=atol.ravel(), t_eval=times, events=guard)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    report["evaluations"] = sol.nfev
    for col, key in enumerate(keys):
        q = sol.y[:q0.size].reshape(r, len(keys), -1)[:, col]
        eps = patch_linear @ q + patch_quad @ (q[ii]*q[jj])
        check = asm.surface_strain(p.full(cm.field(q[:, 0])), patch[::4], ct.H)[1]
        np.testing.assert_allclose(eps[0], check, atol=1e-13)
        with np.load(ct.OUT / "fresh" / "reference" / f"ref_{key}_k4.npz") as ref:
            er = ref["strain"][:, 1]
            np.testing.assert_allclose(times, ref["t"], atol=1.e-12)
        baseline = json.loads((ec.OUT / f"pred_ranked16_{key}.json").read_text())
        pct = float(100*np.sqrt(np.mean((eps-er)**2))/np.max(np.abs(er)))
        report["cases"][key] = dict(error_pct=pct, baseline_pct=baseline["error_pct"])
        print(key, pct, flush=True)
    report["seconds"] = perf_counter()-start
    output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=int, default=897)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=164)
    parser.add_argument("--prepare", type=Path, help="Export inputs for cubature_online.py and skip integration")
    run(**vars(parser.parse_args()))
