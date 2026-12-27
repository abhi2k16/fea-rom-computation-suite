# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch12_panel.py -- the model problem of Chapter 16 (reduced models without the matrices, file ch12 since version 3): a clamped aluminium panel that
bends by more than its thickness.  300 x 200 x 1.2 mm, four-node shallow-shell elements with nonlinear membrane strain (Quad4Marguerre).

`Panel` plays the vendor's program: `static(load)` and `motion(pressure, dt)` accept loads and return displacements.  SI units.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from fea_engine import D_mindlin_plate, D_plane_stress, FESystem, Material, Quad4Marguerre
from fea_engine.mesh import Mesh, rectangle_mesh

LX, LY, H = 0.3, 0.2, 0.0012
MAT = Material(E=70e9, nu=0.33, rho=2700.0)
D = (H * D_plane_stress(MAT), *D_mindlin_plate(MAT, H))
RHO = np.diag([MAT.rho * H] * 3 + [MAT.rho * H ** 3 / 12] * 2)
ALPHA = 0.05                                                                   # algorithmic damping of the time integration, same in all models
ZETA = 0.02                                                                    # of the first mode, damping proportional to mass


def factor(A):
    return sl.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


class Panel:
    def __init__(self, nx=24, ny=16):
        m = rectangle_mesh(LX, LY, nx, ny); xy = self.xy = m.nodes; self.el = np.asarray(m.elements); s = FESystem(Mesh(np.c_[xy, 0 * xy[:, 0]], m.elements, dim=3), Quad4Marguerre(), sparse=True); s.assemble_mass(RHO)
        edge = np.flatnonzero((xy[:, 0] < 1e-12) | (xy[:, 0] > LX - 1e-12) | (xy[:, 1] < 1e-12) | (xy[:, 1] > LY - 1e-12)); s.fix_dofs(edge, [0, 1, 2, 3, 4]); self.free = f = np.asarray(s.free_dofs); self.nd, self.n = s.n_dof, len(f)
        self.shell = Quad4Marguerre(); self.coords = np.asarray(s.mesh.nodes, float)[self.el]; self.dofs = (5 * self.el[:, :, None] + np.arange(5)).reshape(len(self.el), 20); loc = np.full(self.nd, -1); loc[f] = np.arange(self.n)
        r, c = loc[self.dofs][:, :, None].repeat(20, 2), loc[self.dofs][:, None, :].repeat(20, 1); self._keep = (r >= 0) & (c >= 0); key, self._pos = np.unique((r * self.n + c)[self._keep], return_inverse=True); self._ind, self._ptr = (key % self.n).astype(np.int32), np.searchsorted(key // self.n, np.arange(self.n + 1)).astype(np.int32)
        self.M = sp.csr_matrix(s.M)[f][:, f].tocsr(); self.K = self.tangent(np.zeros(self.n)); self.w = f % 5 == 2; up = np.zeros(self.nd); up[2::5] = 1.0; self.pressure = np.where(self.w, self.M @ up[f], 0.0) / (MAT.rho * H); self.mid = self.dof(LX / 2, LY / 2); self.geo = self.shell._batch_geometry(self.coords, D[1], D[2])
        lam, V = sl.eigsh(self.K, 30, self.M, sigma=0); o = np.argsort(lam); self.lam, self.V = lam[o], V[:, o]; self.c = 2 * ZETA * np.sqrt(self.lam[0])

    def dof(self, x, y):
        return int(np.searchsorted(self.free, 5 * np.argmin(((self.xy - [x, y]) ** 2).sum(axis=1)) + 2))

    def every(self, u):
        x = np.zeros(self.nd); x[self.free] = u; return x

    def force(self, u):
        fe = self.shell.internal_force_batch(self.coords, self.every(u)[self.dofs], D, geometry=getattr(self, "geo", None)); return np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=self.nd)[self.free]

    def tangent(self, u):
        ke = self.shell.tangent_stiffness_batch(self.coords, self.every(u)[self.dofs], D, geometry=getattr(self, "geo", None)); return sp.csr_matrix((np.bincount(self._pos, weights=ke[self._keep], minlength=len(self._ind)), self._ind, self._ptr), shape=(self.n, self.n))

    def static(self, F, steps=6):
        """Nonlinear static displacement for the load vector F."""
        u = np.zeros(self.n)
        for k in range(1, steps + 1):
            for _ in range(40):
                r = F * k / steps - self.force(u)
                if np.linalg.norm(r) < 1e-9 * np.linalg.norm(F):
                    break
                u = u + factor(self.tangent(u)).solve(r)
            else:
                raise RuntimeError("no convergence")
        return u

    def motion(self, p, dt, u0=None, damped=True, keep=None, state=None):
        """Implicit HHT-alpha method (alpha = ALPHA) under the uniform pressure history p; displacement of the centre, or of all DOFs with
        keep="all".  ``state`` = (u, v, a) continues a run whose last pressure is p[0]; the state at the end is left in ``self.state``."""
        n, c, al = self.n, self.c if damped else 0.0, ALPHA; be, ga = (1 + al) ** 2 / 4, 0.5 + al
        if state is None:
            u, v = np.zeros(n) if u0 is None else u0.copy(), np.zeros(n); a = factor(self.M.tocsr()).solve(p[0] * self.pressure - self.force(u))
        else:
            u, v, a = state
        out = [u[self.mid] if keep is None else u.copy()]; b = 1 / (be * dt ** 2) + (1 - al) * c * ga / (be * dt); self.solves = 0; lu = None; rest = al * (p[0] * self.pressure - self.force(u) - c * (self.M @ v))
        for q in p[1:]:
            up, vp = u + dt * v + dt * dt * (0.5 - be) * a, v + dt * (1 - ga) * a; x = u.copy(); F = q * self.pressure; old = None; size = np.linalg.norm(F) + 1e-3 * np.linalg.norm(self.M @ up) / (be * dt ** 2) + 1e-9
            for it in range(60):
                an = (x - up) / (be * dt ** 2); vn = vp + ga * dt * an; inner = F - self.force(x) - c * (self.M @ vn); r = (1 - al) * inner + rest - self.M @ an; e = np.linalg.norm(r)
                if it and e < 1e-7 * size:
                    break
                if lu is None or it > 8 or (old is not None and e > 0.35 * old):  # new tangent only if the old one converges slowly
                    lu = factor((1 - al) * self.tangent(x) + b * self.M); self.solves += 1
                old = e; x = x + lu.solve(r)
            else:
                raise RuntimeError("no convergence in time: step %d, residual %.1e, size %.1e, deflection %.2f" % (len(out), e, size, u[self.mid] / H))
            u, v, a, rest = x, vn, an, al * inner; out.append(u[self.mid] if keep is None else u.copy())
        self.state = (u, v, a); return np.array(out)

    def strain(self, u, x, y):
        """Strain e_xx at the upper and lower surface, mean of the elements at (x, y)."""
        near = np.abs(self.coords[:, :, :2] - [x, y]).max(axis=2).min(axis=1) < 1e-9; ue = self.every(u)[self.dofs[near]]; dN, dA, _, _ = self.shell._batch_geometry(self.coords[near], D[1], D[2]); g = lambda comp, d: np.einsum("ega,ea->eg", dN[:, :, d, :], ue[:, comp::5]); wx = g(2, 0); mem = g(0, 0) + 0.5 * wx ** 2; kap = g(3, 0); m = lambda q: float((q * dA).sum() / dA.sum()); return m(mem) - H / 2 * m(kap), m(mem) + H / 2 * m(kap), m(mem)


def main():
    import time
    for q in ((12, 8), (24, 16), (48, 32)):
        t = time.time(); p = Panel(*q); u = p.static(2e4 * p.pressure, 8); print(q, p.n, (np.sqrt(p.lam[:8]) / 2 / np.pi).round(1), "w/h %.4f %.4f" % (u[p.mid] / H, p.static(5e4 * p.pressure, 10)[p.mid] / H), "strain centre", np.round(1e6 * np.array(p.strain(u, LX / 2, LY / 2))), "%.1f s" % (time.time() - t), flush=True)
    p = Panel(); R = np.random.default_rng(0); q = 4e3 * R.standard_normal(200); t = time.time(); p.motion(q, 1e-4); print("200 steps", time.time() - t, "tangents", p.solves)


if __name__ == "__main__":
    main()
