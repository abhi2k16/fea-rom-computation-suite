# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
independent_check.py -- the bulk phase-field model against a second, separately written solver.

  python independent_check.py [--n 12]          notched plate in tension and shear, several splits   (~5 min with --n 12)

The reference below shares no code with ``fea_engine.phase_field``: it evaluates the energy with full 3x3 tensors and numerical
eigenvectors, has its own bilinear element, and minimises displacement and damage in turn with SciPy's L-BFGS-B, which also
enforces the bounds d_old <= d <= 1.  Both codes get the same mesh, load steps and tolerances, so the load curves must agree.
It is a check of the implementation, not of the physics.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (alternate minimisation).
- Pham et al. (2011) Int. J. Damage Mech. 20:618 (AT1); Miehe et al. (2010) CMAME 199:2765 and Amor et al. (2009) JMPS 57:1209
  (splits); He & Shao (2019) J. Appl. Mech. 86:041005 (split for anisotropic elasticity).
"""
import argparse

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import minimize

from fea_engine.fracture import slit_rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE, run_displacement_control
from fea_engine.phase_field_anisotropic import fibre_tensor, orthotropic_stiffness

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
E, NU, GC, K_RES = 210.0, 0.3, 2.7e-3, 1e-6
S2 = np.sqrt(2.0)


class Reference:
    """Plane strain, square elements of side ``h``; energy and gradient only, no matrices."""

    def __init__(self, nodes, elems, h, ell, model, split, C=None, A=None):
        self.x, self.el, self.h, self.ell, self.model, self.split = nodes, elems, h, ell, model, split
        self.A = np.eye(2) if A is None else A
        self.lam, self.mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
        if split == "he":                                                  # Kelvin components xx, yy, zz, xy
            v = np.array([1, 1, 1, S2])
            self.root = np.real(sqrtm(C * np.outer(v, v)))
        g = 0.5 - 0.5 / np.sqrt(3.0)
        self.shape = []                                                    # value and gradient on [0, h]^2
        for a, b in ((g, g), (1 - g, g), (1 - g, 1 - g), (g, 1 - g)):
            N = np.array([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b])
            G = np.array([[-(1 - b), 1 - b, b, -b], [-(1 - a), -a, a, 1 - a]]) / h
            self.shape.append((N, G))

    @staticmethod
    def positive(T):
        w, Q = np.linalg.eigh(T)
        return (Q * np.maximum(w, 0.0)[:, None, :]) @ Q.swapaxes(1, 2)

    def parts(self, e):
        """Energies and stresses (3x3) of the degraded and the kept part."""
        I, tr = np.eye(3), np.trace(e, axis1=1, axis2=2)
        dot = lambda a, b: np.sum(a * b, axis=(1, 2))
        if self.split == "he":
            k = np.stack([e[:, 0, 0], e[:, 1, 1], e[:, 2, 2], S2 * e[:, 0, 1]], 1) @ self.root
            T = np.zeros_like(e)
            T[:, 0, 0], T[:, 1, 1], T[:, 2, 2], T[:, 0, 1], T[:, 1, 0] = k[:, 0], k[:, 1], k[:, 2], k[:, 3] / S2, k[:, 3] / S2
            P = self.positive(T)
            out = []
            for X in (P, T - P):
                s = np.stack([X[:, 0, 0], X[:, 1, 1], X[:, 2, 2], S2 * X[:, 0, 1]], 1) @ self.root
                Y = np.zeros_like(e)
                Y[:, 0, 0], Y[:, 1, 1], Y[:, 0, 1], Y[:, 1, 0] = s[:, 0], s[:, 1], s[:, 3] / S2, s[:, 3] / S2
                out.append((0.5 * dot(X, X), Y))
            return out
        lam, mu = self.lam, self.mu
        whole = 0.5 * lam * tr ** 2 + mu * dot(e, e), lam * tr[:, None, None] * I + 2 * mu * e
        if self.split == "none":
            return whole, (0 * tr, 0 * e)
        tp = np.maximum(tr, 0.0)
        if self.split == "spectral":
            P = self.positive(e)
            plus = 0.5 * lam * tp ** 2 + mu * dot(P, P), lam * tp[:, None, None] * I + 2 * mu * P
        else:
            kap, D = lam + 2 * mu / 3, e - tr[:, None, None] * I / 3
            plus = 0.5 * kap * tp ** 2 + mu * dot(D, D), kap * tp[:, None, None] * I + 2 * mu * D
        return plus, (whole[0] - plus[0], whole[1] - plus[1])

    def energy(self, U, d):
        """Total energy, its gradient in U and in d, and the elastic part."""
        u, de, w = U.reshape(-1, 2)[self.el], d[self.el], 0.25 * self.h ** 2
        fu, fd, W, Wel = np.zeros((len(self.x), 2)), np.zeros(len(self.x)), 0.0, 0.0
        cw = 2.0 if self.model == "AT2" else 8.0 / 3.0
        for N, G in self.shape:
            H = np.einsum("eni,jn->eij", u, G)
            e = np.zeros((len(u), 3, 3))
            e[:, :2, :2] = 0.5 * (H + H.swapaxes(1, 2))
            (p1, s1), (p2, s2) = self.parts(e)
            dq, gd = de @ N, de @ G.T
            g = (1 - dq) ** 2 + K_RES
            loc, dloc = (dq ** 2, 2 * dq) if self.model == "AT2" else (dq, np.ones_like(dq))
            Ag = gd @ self.A
            Wel += w * np.sum(g * p1 + p2)
            W += w * GC / cw * np.sum(loc / self.ell + self.ell * np.sum(gd * Ag, 1))
            s = (g[:, None, None] * s1 + s2)[:, :2, :2]
            np.add.at(fu, self.el, w * np.einsum("eij,jn->eni", s, G))
            np.add.at(fd, self.el, w * (np.outer(-2 * (1 - dq) * p1 + GC / cw * dloc / self.ell, N) + 2 * GC / cw * self.ell * Ag @ G))
        return W + Wel, fu.ravel(), fd, Wel

    def step(self, U, d, dofs, values, tol):
        """Minimise in U, then in d >= d_old, until the energy settles."""
        U, d, low = U.copy(), d.copy(), d.copy()
        U[dofs] = values
        free = np.setdiff1d(np.arange(len(U)), dofs)
        opt, last = dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-11, maxcor=40), np.inf
        for _ in range(3000):
            def fu(z):
                U[free] = z
                r = self.energy(U, d)
                return r[0] * 1e6, r[1][free] * 1e6
            U[free] = minimize(fu, U[free], jac=True, method="L-BFGS-B", options=opt).x

            def fd(z):
                r = self.energy(U, z)
                return r[0] * 1e6, r[2] * 1e6
            r = minimize(fd, d, jac=True, method="L-BFGS-B", bounds=list(zip(low, np.ones(len(d)))), options=opt)
            moved, d = np.abs(r.x - d).max(), r.x
            if abs(r.fun - last) <= tol * abs(r.fun) and moved < 1e-4:
                break
            last = r.fun
        return U, d


def case(name, n, loading, model, split, C=None, A=None, steps=8, tol=1e-8, scale=1.0):
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, n, n, (0, 0.5))
    ell = 2.0 / n
    bot, top = np.flatnonzero(nodes[:, 1] < 1e-9), np.flatnonzero(nodes[:, 1] > 1 - 1e-9)
    fixed, load = (np.r_[2 * bot, 2 * bot + 1], 2 * top + 1) if loading == "tension" else (np.r_[2 * bot, 2 * bot + 1, 2 * top + 1], 2 * top)
    amps = np.linspace(0, {"tension": 7.5e-3, "shear": 14e-3}[loading] * scale, steps + 1)[1:]
    m = PhaseFieldFE(nodes, el, E, NU, GC, ell, model=model, split=split, irreversibility="bound", k=K_RES, C=C, A=A)
    r = run_displacement_control(m, fixed, load, np.ones(len(load)), amps, tol_energy=tol, tol_d=1e-4, max_iter=3000)
    q = Reference(nodes, el, 1.0 / n, ell, model, split, C, A)
    U, d, F = np.zeros(2 * len(nodes)), np.zeros(len(nodes)), []
    for a in amps:
        U, d = q.step(U, d, np.r_[fixed, load], np.r_[np.zeros(len(fixed)), np.full(len(load), a)], tol)
        F.append(q.energy(U, d)[1][load].sum())
    F = np.array(F)
    print("%-38s peak %.5f / %.5f kN  largest difference: load %.2f%% of peak, damage %.4f  final max damage %.2f" % (
        name, r["force"].max(), F.max(), 100 * np.abs(F - r["force"]).max() / F.max(), np.abs(d - m.d).max(), d.max()), flush=True)
    return np.abs(F - r["force"]).max() / F.max(), np.abs(d - m.d).max()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=12)
    n = p.parse_args().n
    ply = orthotropic_stiffness(210, 70, 70, 40, 0.3, 0.3, 0.35, 30)
    print("package / independent reference")
    case("tension, AT2, spectral", n, "tension", "AT2", "spectral")
    case("shear, AT2, spectral", n, "shear", "AT2", "spectral")
    case("shear, AT1, amor", n, "shear", "AT1", "amor")
    case("tension, AT1, none", n, "tension", "AT1", "none")
    case("tension, ply 30 deg, He-Shao, fibre 2x", n, "tension", "AT2", "he", ply, fibre_tensor(30, 2.0), scale=1.7)
    case("shear, ply 30 deg, He-Shao, fibre 2x", n, "shear", "AT2", "he", ply, fibre_tensor(30, 2.0), scale=1.7)


if __name__ == "__main__":
    main()
