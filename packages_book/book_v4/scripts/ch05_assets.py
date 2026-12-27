# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch05_assets.py -- figures, tables and number macros of Chapter 5 (nonlinear statics and dynamics), version 4.

Grown out of book_v3/scripts/ch05_assets.py, ch05_newton.py and ch05_snapthrough.py: the same runs, plus the solved model problem, Newton
residuals with exact and frozen tangent, a soft loading rod (snap-back), a neo-Hookean bar, J2 plasticity in three dimensions, larger rotations of
the elastica and a shallow arch of solid elements against shallow-arch theory.  The mesh pictures are in materials_meshes.py (ch05).
Writes figures/ch05_*.pdf, tables/ch05_*, tables/numbers_ch05.tex.  Run from the repository root (about five minutes, arch runs are cached):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch05_assets.py [exp_objectivity fig_newton ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import platform
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import elements as elmod
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem
from fea_engine import nonlinear_solver as nls
from fea_engine.material import PlasticMaterial1D

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.dirname(HERE)
FIG, TAB = os.path.join(BOOK, "figures"), os.path.join(BOOK, "tables")
sys.path.insert(0, HERE)
import palette as pal                                                    # sketches; plots keep the four colours below
from ch17_assets import BLUE, CACHE, GOLD, GREY, RED                     # also sets the figure style of version 4


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)


def panel(ax, title):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_title(title); [ax.spines[s].set_visible(False) for s in ("top", "right")]


NUM = {}


def num(k, v):
    NUM[k] = v


def sci(x):
    """x as LaTeX scientific notation (math mode included)."""
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


# ------------------------------------------------------------------------------------------ (A) objectivity
def exp_objectivity():
    X = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    D = 1.0e3 / (1 - 0.3 ** 2) * np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, (1 - 0.3) / 2]])
    el_tl, el_lin = elmod.Quad4PlaneStressTL(), elmod.Quad4PlaneStress()
    K_lin = el_lin.stiffness(X, D)
    th = np.radians(np.linspace(0, 180, 91))
    f_tl, f_lin = [], []
    for a in th:
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        u = ((X @ R.T) - X).ravel()                    # rigid rotation about the origin
        f_tl.append(np.linalg.norm(el_tl.internal_force(X, u, D)))
        f_lin.append(np.linalg.norm(K_lin @ u))
    f_tl, f_lin = np.array(f_tl), np.array(f_lin)
    deg = np.degrees(th)
    # logarithmic force axis, linear angle axis (0 degrees is not plotted: both forces are exactly zero there)
    deg = np.degrees(th)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained", width_ratios=[0.8, 1.3]); a = ax[0]
    a.fill(*X.T, color=pal.UPPER, ec=pal.INK, alpha=0.95); al = np.radians(35); Rm = np.array([[np.cos(al), -np.sin(al)], [np.sin(al), np.cos(al)]]); a.fill(*(X @ Rm.T).T, color=pal.LOWER, ec=pal.INK, alpha=0.85)
    q = np.linspace(0, al, 30); a.plot(1.25 * np.cos(q), 1.25 * np.sin(q), color=pal.FRAME, lw=2); a.annotate("", 1.25 * np.array([np.cos(al), np.sin(al)]), 1.25 * np.array([np.cos(al - 0.1), np.sin(al - 0.1)]), arrowprops=dict(arrowstyle="-|>", color=pal.FRAME, lw=2, mutation_scale=16)); a.text(1.32, 0.42, "rotation", color=pal.FRAME)
    a.set(aspect="equal", xlim=(-0.75, 1.95), ylim=(-0.15, 1.5), title="One element, turned rigidly"); a.axis("off"); a = ax[1]
    a.semilogy(deg[1:], f_lin[1:], color=RED, label="linear kinematics"); a.semilogy(deg[1:], f_tl[1:], color=BLUE, label="total Lagrangian")
    a.set(xlim=(0, 180), ylim=(1e-14, 1e7), xlabel="angle (degrees)", ylabel="norm of the forces", title="Forces that should be zero"); a.legend(loc="center right"); save(fig, "ch05_objectivity.pdf")
    i10, i90 = int(np.argmin(abs(deg - 10))), int(np.argmin(abs(deg - 90)))
    num("cnlObjTLMax", sci(f_tl.max()))
    num("cnlObjLinTen", f"{f_lin[i10]:.2f}")
    num("cnlObjLinNinety", f"{f_lin[i90]:.2f}")
    num("cnlObjLinMax", f"{f_lin.max():.2f}")
    print(f"objectivity: TL max {f_tl.max():.2e}; linear at 10 deg {f_lin[i10]:.3f}, 90 deg {f_lin[i90]:.3f}", flush=True)


# ------------------------------------------------------------------------------------------ (B) tangent check
def fd_tangent(el, X, u, mat, h=1e-6):
    n = len(u)
    K = np.zeros((n, n))
    for j in range(n):
        up, um = u.copy(), u.copy()
        up[j] += h; um[j] -= h
        K[:, j] = (el.internal_force(X, up, mat) - el.internal_force(X, um, mat)) / (2 * h)
    return K


def exp_tangent():
    rng = np.random.default_rng(3)
    D2 = 2.1e5 / (1 - 0.09) * np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]])
    from fea_engine.material import Material
    mat3 = Material(E=2.1e5, nu=0.3)
    Xq = np.array([[0, 0], [1, 0], [1.1, 1], [0, 0.9]], float)
    Xh = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    Xt = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5], [.5, 0, .5], [0, .5, .5]], float)
    Xtr = np.array([[0.0, 0.0], [1.0, 0.2]])
    Xb = np.array([[0.0, 0.0], [1.0, 0.1]])
    cases = [("Quad4PlaneStressTL", elmod.Quad4PlaneStressTL(), Xq, D2, 0.05, "plane-stress $D$"),
             ("Hex8SolidTL", elmod.Hex8SolidTL(), Xh, mat3, 0.05, "\\code{Material}"),
             ("Tet10SolidTL", elmod.Tet10SolidTL(), Xt, mat3, 0.05, "\\code{Material}"),
             ("TrussTL2D", elmod.TrussTL2D(), Xtr, (210e9, 2e-4), 0.1, "$(E,A)$"),
             ("Beam2DCorotational", elmod.Beam2DCorotational(), Xb, (2.1e5, 1.0, 0.05), 0.05, "$(E,A,I)$")]
    rows = []
    for name, el, X, mat, amp, mt in cases:
        n = el.n_nodes * el.dofs_per_node
        u = amp * rng.standard_normal(n)
        if name == "Beam2DCorotational":
            u[2::3] *= 0.5
        K = el.tangent_stiffness(X, u, mat)
        Kf = fd_tangent(el, X, u, mat)
        rel = np.linalg.norm(K - Kf) / np.linalg.norm(Kf)
        sym = np.linalg.norm(K - K.T) / np.linalg.norm(K)
        rows.append((name, mt, n, rel, sym))
        print(f"tangent {name}: {n} dofs, |K-K_fd|/|K_fd| = {rel:.1e}, asymmetry {sym:.1e}", flush=True)
    with open(os.path.join(TAB, "ch05_tangent.tex"), "w") as fh:
        fh.write("\\begin{tabular}{llrrr}\n\\toprule\nelement & \\code{mat} & dofs & $\\|K_T-K_{fd}\\|/\\|K_{fd}\\|$ & $\\|K_T-K_T^{\\top}\\|/\\|K_T\\|$ \\\\\n\\midrule\n")
        for name, mt, n, rel, sym in rows:
            fh.write(f"\\code{{{name}}} & {mt} & {n} & {sci(rel)} & {sci(sym)} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    num("cnlTangentWorst", sci(max(r[3] for r in rows)))


# ------------------------------------------------------------------------------------------ (C) von Mises truss
A_HALF, H0, E_, A_ = 1.0, 0.10, 210e9, 2e-4
L0 = np.sqrt(A_HALF ** 2 + H0 ** 2)
P_cf = lambda d: (E_ * A_ / L0 ** 3) * d * (H0 - d) * (2 * H0 - d)


def truss():
    mesh = Mesh(nodes=np.array([[-A_HALF, 0.0], [0.0, H0], [A_HALF, 0.0]]), elements=np.array([[0, 1], [1, 2]], dtype=int), dim=2)
    fes = FESystem(mesh, elmod.TrussTL2D())
    fes.fix_dofs([0, 2], [0, 1])
    return fes, 1 * fes.npn + 1


def exp_vonmises():
    dpk = H0 * (3 - np.sqrt(3)) / 3
    Ppk = P_cf(dpk)
    num("cnlTrussPeak", f"{Ppk:.0f}")
    num("cnlTrussPeakDelta", f"{dpk * 1e3:.2f}")
    fes, _ = truss()
    fes.add_nodal_force([1], 1, -1.1 * Ppk)
    try:
        nls.solve_nonlinear_static(fes, (E_, A_), n_steps=20, tol=1e-12)
        failed = False; msg = ""
    except RuntimeError as exc:
        failed = True; msg = str(exc)
    num("cnlLoadCtrlFailed", "fails" if failed else "converges")
    fes, cd = truss()
    dd = np.linspace(0.0, 2 * H0, 81)
    Udc, R = nls.solve_nonlinear_displacement_control(fes, (E_, A_), cd, -dd, tol=1e-12, max_iter=50)
    Pdc = -R
    err_dc = np.max(np.abs(Pdc - P_cf(dd))) / np.abs(Pdc).max()
    fes, cd = truss()
    fes.add_nodal_force([1], 1, -1.0)
    lam, Ual = nls.solve_nonlinear_arc_length(fes, (E_, A_), delta_L=0.01, n_steps=60, tol=1e-10, max_iter=60)
    dal = -Ual[:, cd]
    ref = P_cf(dal)
    sig = np.abs(ref) > 1e-4 * np.abs(ref).max()
    keep = dal <= 2.0 * H0                    # the path up to the inversion at 2 h0 (the points of the listing and the figure)
    err_al = np.max(np.abs(lam[keep] - ref[keep])) / lam[keep].max()      # one measure for all methods: error / peak load
    num("cnlTrussALPeak", f"{lam[keep].max():.0f}")
    num("cnlTrussErrDC", sci(err_dc)); num("cnlTrussErrAL", sci(err_al))
    # the output block printed under the listing of the chapter: the lines of that listing, run here
    with open(os.path.join(TAB, "ch05_vm_output.txt"), "w") as fh:
        fh.write(f"limit load {Ppk:.0f} N at apex deflection {dpk*1e3:.2f} mm\n")
        fh.write(f"load control at 1.1 P_max: {'failed - ' + msg[:60] if failed else 'converged'}\n")
        fh.write(f"displacement control: peak load {np.max(Pdc):.0f} N, worst error against the closed form {err_dc:.1e}\n")
        fh.write(f"arc length: {int(keep.sum())} points up to {2*H0*1e3:.0f} mm, peak load {lam[keep].max():.0f} N, worst error {err_al:.1e}\n")
    num("cnlTrussALpts", f"{int((dal <= 2.0 * H0).sum())}")
    # Koiter--Newton: reference load = the limit load, so lambda is of order one; cubic predictor, chord corrector
    def run_kn(**kw):
        f, c_ = truss(); f.add_nodal_force([1], 1, -Ppk)
        l_, U_ = nls.solve_nonlinear_koiter_newton(f, (E_, A_), delta_L=0.01, n_steps=60, tol=1e-10, max_iter=60, **kw)
        d_ = -U_[:, c_]; P_ = l_ * Ppk
        return d_, P_
    import io, contextlib
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):                # the corrector's own log: iterations and retries
        dkn, Pkn = run_kn(max_growth_iters=0, verbose=True)
    _log = _buf.getvalue().splitlines()
    num("cnlTrussKNits", str(sum(l.strip().startswith("it ") for l in _log)))
    num("cnlTrussKNretries", str(sum("shrinking and retrying" in l for l in _log)))
    kn_keep = dkn <= 2.0 * H0
    err_kn = np.max(np.abs(Pkn - P_cf(dkn))[kn_keep]) / Pkn[kn_keep].max()
    num("cnlTrussErrKN", sci(err_kn)); num("cnlTrussKNpts", f"{int(kn_keep.sum())}")
    dkd, Pkd = run_kn()                       # default settings: the step grows by 2**6 at every step
    num("cnlTrussKNdefStep", f"{dkd[1] * 1e3:.0f}")
    num("cnlTrussKNdefErr", sci(np.max(np.abs(Pkd - P_cf(dkd))[1:] / np.abs(P_cf(dkd))[1:])))
    print(f"koiter-newton: fixed step {int(kn_keep.sum())} pts err {err_kn:.1e}; default growth first step {dkd[1]*1e3:.0f} mm", flush=True)
    print(f"truss: P_peak {Ppk:.1f} N at {dpk*1e3:.2f} mm; load control past peak {'fails' if failed else 'converges'}; "
          f"disp-control err {err_dc:.1e}; arc-length err {err_al:.1e}, delta up to {dal.max()*1e3:.1f} mm", flush=True)
    dr, Pr, de, le, dmax = soft_rod(Ppk)
    d = np.linspace(0, 2 * H0, 400); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained"); a = ax[0]
    a.plot(d * 1e3, P_cf(d) / 1e3, "k", lw=1, label="closed form"); a.plot(dd * 1e3, Pdc / 1e3, "o", ms=4, mfc="none", color=BLUE, label="displacement control")
    a.plot(dal[keep] * 1e3, lam[keep] / 1e3, "x", ms=6, color=RED, label="arc length"); a.plot(dkn[kn_keep] * 1e3, Pkn[kn_keep] / 1e3, "+", ms=8, color=GOLD, label="Koiter\u2013Newton")
    a.axhline(Ppk / 1e3, color=GREY, ls=":"); a.text(198, Ppk / 1e3 + 0.6, "limit load", ha="right", va="bottom"); a.set(xlabel="apex deflection $\\delta$ (mm)", ylabel="load $P$ (kN)", title="Truss, pushed directly", ylim=(-19, 21)); a.legend(loc="lower left")
    a = ax[1]; a.plot(dr * 1e3, Pr / 1e3, "k", lw=1, label="closed form"); a.plot(de * 1e3, le / 1e3, "x", ms=6, color=RED, label="arc length"); a.axvline(dmax * 1e3, color=GREY, ls=":");
    a.set(xlabel="displacement of the loaded end (mm)", title="The same truss, pushed through a soft rod", ylim=(-19, 21), xlim=(-5, 255)); a.legend(loc="upper right"); save(fig, "ch05_vonmises.pdf")


def soft_rod(Ppk, Lr=1.0, share=0.25):
    """The truss pushed through an elastic rod of ``share`` of the truss's initial stiffness.  The loaded end moves back (snap-back) if the rod is
    softer than the steepest descent of the truss, which is half its initial stiffness.  Closed form: the two parts carry the same load."""
    from scipy.optimize import brentq
    from fea_engine.mesh import MultiBlockMesh
    k0 = 2 * E_ * A_ * H0 ** 2 / L0 ** 3; Ar = share * k0 * Lr / E_
    rod = lambda e: E_ * Ar / (2 * Lr ** 3) * e * (2 * Lr - e) * (Lr - e)            # load of the rod shortened by e, same strain measure as the element
    end = lambda d: d + np.array([brentq(lambda q: rod(q) - p, -0.35 * Lr, 0.35 * Lr) for p in P_cf(d)])

    def build():
        m = MultiBlockMesh(nodes=np.array([[-A_HALF, 0.0], [0.0, H0], [A_HALF, 0.0], [0.0, H0 + Lr]]), blocks={"truss": np.array([[0, 1], [1, 2]]), "rod": np.array([[1, 3]])}, dim=2)
        f = FESystem(m, {"truss": elmod.TrussTL2D(), "rod": elmod.TrussTL2D()}); f.fix_dofs([0, 2], [0, 1]); f.fix_dofs([1, 3], [0]); f.add_nodal_force([3], 1, -1.0); return f
    mat = {"truss": (E_, A_), "rod": (E_, Ar)}; f = build()
    lam, U = nls.solve_nonlinear_arc_length(f, mat, delta_L=0.01, n_steps=45, tol=1e-9, max_iter=60); d, D = -U[:, 3], -U[:, 7]; keep = d <= 2 * H0
    err = np.abs(D[keep] - end(d[keep])).max() / H0, np.abs(lam[keep] - P_cf(d[keep])).max() / Ppk; dd = np.linspace(0, 2 * H0, 801); DD = end(dd); a = int(np.argmax(np.diff(DD) < 0)); b = a + int(np.argmax(np.diff(DD[a:]) > 0))
    num("cnlRodShare", f"{100 * share:.0f}"); num("cnlRodErr", sci(max(err))); num("cnlRodMax", f"{DD[a] * 1e3:.0f}"); num("cnlRodMin", f"{DD[b] * 1e3:.0f}"); num("cnlRodPts", int(keep.sum())); num("cnlRodLoad", f"{P_cf(dd[a]) / 1e3:.1f}"); num("cnlRodLoadB", f"{P_cf(dd[b]) / 1e3:.1f}")
    g = build(); path = np.linspace(0, 1.3 * DD[a], 60)
    try:
        U2, R2 = nls.solve_nonlinear_displacement_control(g, mat, 7, -path, tol=1e-6, max_iter=50); d2 = -U2[:, 3]; k = int(np.argmax(np.diff(d2))); num("cnlRodDC", "jumps"); num("cnlRodJumpA", f"{d2[k] * 1e3:.0f}"); num("cnlRodJumpB", f"{d2[k + 1] * 1e3:.0f}"); num("cnlRodJumpAt", f"{path[k + 1] * 1e3:.0f}"); print("rod, displacement control: jump", d2[k], d2[k + 1], "at", path[k + 1])
    except RuntimeError as exc:
        num("cnlRodDC", "fails"); print("rod, displacement control:", exc)
    print("soft rod: errors", err, "turns at", DD[a], DD[b]); return DD, P_cf(dd), D[keep], lam[keep], DD[a]


# ------------------------------------------------------------------------------------------ (D) plasticity
def exp_plasticity():
    E, sy, H, A, L = 200e9, 250e6, 5e9, 1.0e-4, 1.0
    el, mat = elmod.TrussPlastic2D(), (PlasticMaterial1D(E=E, sigma_y=sy, H=H), 1.0e-4)
    X = np.array([[0.0, 0.0], [L, 0.0]])
    st = el.init_state()
    peak = 1.8 * sy
    e_peak = peak / E + (peak - sy) / H
    n1 = 1000
    path = np.concatenate([np.linspace(0, e_peak, n1 + 1), np.linspace(e_peak, -0.6 * e_peak, 2 * n1 + 1)[1:]])
    sig, epsp = [], []
    for e in path:
        u = np.array([0, 0, e * L, 0.0])
        f = el.internal_force(X, u, mat, state=st)
        sig.append(f[2] / A)
        st = el.commit_state(X, u, mat, st)
        epsp.append(st["eps_p"])
    sig = np.array(sig)
    # hand solution: the loop is a polygon whose corners follow from E, sigma_y, H alone (no return map)
    ET, e_y = E * H / (E + H), sy / E
    e_rev = e_peak - 2 * peak / E                       # strain at which the reversed branch yields (at -peak)
    up, dn = path[:n1 + 1], path[n1 + 1:]
    s_ref = np.concatenate([np.where(up <= e_y, E * up, sy + ET * (up - e_y)),
                            np.where(dn >= e_rev, peak - E * (e_peak - dn), -peak + ET * (dn - e_rev))])
    err = np.abs(sig - s_ref).max() / peak
    slope = np.diff(sig) / np.diff(path)
    rev = n1 + 1 + int(np.flatnonzero(slope[n1:] < 0.9 * E)[0]) if (slope[n1:] < 0.9 * E).any() else None
    sig_rev = sig[rev - 1]            # stress at which the reversed branch leaves the elastic line
    num("cnlPlPeak", f"{sig[:n1 + 1].max() / sy:.2f}")
    num("cnlPlReverseYield", f"{-sig_rev / sy:.2f}")
    num("cnlPlHardenedYield", f"{peak / sy:.1f}")
    num("cnlPlErr", sci(err))
    num("cnlPlUnloadSlope", f"{slope[n1] / E:.3f}")
    num("cnlPlTangentSlope", f"{E * H / (E + H) / 1e9:.2f}")
    num("cnlPlMin", f"{sig.min() / sy:.2f}")
    ep_end = st["eps_p"]
    print(f"plasticity: peak {sig.max()/sy:.3f} sy, min {sig.min()/sy:.3f} sy, vs closed form {err:.1e}, unload slope/E {slope[n1]/E:.3f}, reverse yield at {-sig_rev/sy:.3f} sy, "
          f"eps_p end {ep_end:.4e}", flush=True)
    lam, P_fe, P_ex = exp_rubber(); cube = exp_cube(E / 1e6, sy / 1e6, H / 1e6, 1.8)        # N, mm: at zero load the tolerance is absolute
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); a = ax[0]
    a.plot(path * 1e3, sig / 1e6, color=BLUE, label="TrussPlastic2D"); a.plot(path[::60] * 1e3, s_ref[::60] / 1e6, "k.", ms=5, label="hand solution"); a.plot(cube[0] * 1e3, cube[1], "o", mfc="none", color=RED, ms=6, label="Hex8PlasticJ2, one brick")
    a.set(xlabel="strain ($10^{-3}$)", ylabel="stress (MPa)", title="Metal: a load cycle", ylim=(-900, 1500)); a.legend(loc="upper left"); a = ax[1]
    q = np.linspace(lam[0], lam[-1], 200); a.plot(q, q - 1, ":", color=GREY, label="linear law"); a.plot(lam, P_ex, color=BLUE, label="bar, solved directly"); a.plot(lam, P_fe, "o", mfc="none", color=RED, ms=6, label="Tet4NeoHookean")
    a.set(xlabel="stretch, length / first length", ylabel="load / (first area $\\times E$)", title="Neo-Hookean bar, sides free", ylim=(-2.2, 1.4)); a.legend(loc="lower right"); save(fig, "ch05_plasticity.pdf")


def exp_cube(E, sy, H, top):
    """One brick with J2 plasticity, pulled in x with free sides, against the bar: load up to top * sy and back to zero."""
    from fea_engine.material import PlasticMaterialJ2
    from fea_engine.mesh import box_mesh
    f = FESystem(box_mesh(1.0, 1.0, 1.0, 1, 1, 1), elmod.Hex8PlasticJ2()); x = f.mesh.nodes
    for k in range(3):
        f.fix_dofs(np.flatnonzero(x[:, k] < 1e-9), [k])
    pull = np.flatnonzero(x[:, 0] > 1 - 1e-9); f.add_nodal_force(pull, 0, top * sy); f.init_state(); load = np.r_[np.linspace(0, 1, 13), np.linspace(1, 0, 5)[1:]]
    _, U = nls.solve_nonlinear_static(f, PlasticMaterialJ2(E=E, nu=0.3, sigma_y=sy, H=H), load_factors=load, tol=1e-9, max_iter=50); e = U[:, 3 * pull[0]]; s = load * top * sy
    ref = np.where(load[:13] * top <= 1, s[:13] / E, s[:13] / E + (s[:13] - sy) / H); err = max(np.abs(e[:13] - ref).max(), abs(e[-1] - (top - 1) * sy / H)) / ref.max(); num("cnlCubeErr", sci(err)); print("J2 brick against bar", err); return e, s


def exp_rubber():
    """Uniaxial stretch of a cube of Tet4NeoHookean with free sides against the scalar solution of the same energy (free sides: one unknown)."""
    from scipy.optimize import brentq
    from fea_engine.material import NeoHookeanMaterial
    from fea_engine.mesh import box_mesh
    m = NeoHookeanMaterial(E=1.0, nu=0.3); mu, kb = m.mu, m.kappa; b = box_mesh(1.0, 1.0, 1.0, 1, 1, 1); h = b.elements[0]; tets = np.array([[h[i] for i in q] for q in ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))])
    S = lambda l, t: (lambda J, I: (mu * J ** (-2 / 3) * (l * l - I / 3) + kb * (J - 1) * J, mu * J ** (-2 / 3) * (t * t - I / 3) + kb * (J - 1) * J))(l * t * t, l * l + 2 * t * t)        # J times Cauchy stress, along and across
    lam = np.r_[np.linspace(0.4, 1, 7), np.linspace(1.2, 2.4, 7)]; ex = np.array([S(l, brentq(lambda t: S(l, t)[1], 0.3, 2.0))[0] / l for l in lam]); fe = np.zeros(len(lam))
    for part in (np.arange(6, -1, -1), np.arange(6, 14)):
        f = FESystem(Mesh(nodes=b.nodes, elements=tets, dim=3), elmod.Tet4NeoHookean()); x = f.mesh.nodes; [f.fix_dofs(np.flatnonzero(x[:, k] < 1e-9), [k]) for k in range(3)]; end = np.flatnonzero(x[:, 0] > 1 - 1e-9); fr = np.array([q for q in f.free_dofs if q not in 3 * end]); u = np.zeros(f.n_dof)
        for i in part:
            u[3 * end] = lam[i] - 1
            for it in range(40):
                F = np.asarray(f.assemble_internal_force(u, m))
                if np.linalg.norm(F[fr]) < 1e-10:
                    break
                u[fr] -= np.linalg.solve(np.asarray(f.assemble_tangent_stiffness(u, m))[np.ix_(fr, fr)], F[fr])
            fe[i] = F[3 * end].sum()
    err = np.abs(fe - ex).max() / np.abs(ex).max(); num("cnlRubberErr", sci(err)); num("cnlRubberLo", f"{lam[0]:.1f}"); num("cnlRubberHi", f"{lam[-1]:.1f}"); num("cnlRubberTwo", f"{100 * (1 - np.interp(2.0, lam, ex) / 1.0):.0f}"); print("rubber", err); return lam, fe, ex


# ------------------------------------------------------------------------------------------ (E) drivers through FESystem
def exp_drivers():
    from scipy.optimize import brentq
    from fea_engine import NewtonOptions
    dpk = H0 * (3 - np.sqrt(3)) / 3
    Ppk = P_cf(dpk)
    # (1) load control below the limit point, options object
    fes, cd = truss()
    fes.add_nodal_force([1], 1, -0.8 * Ppk)
    opts = NewtonOptions(tol=1e-10, max_iter=40, line_search=True)
    lf, U = nls.solve_nonlinear_static(fes, (E_, A_), n_steps=8, options=opts)
    d_fe = -U[-1, cd]
    d_ref = brentq(lambda d: P_cf(d) - 0.8 * Ppk, 0.0, dpk)
    num("cnlLCdelta", f"{d_fe * 1e3:.3f}")
    num("cnlLCerr", sci(abs(d_fe - d_ref) / d_ref))
    # (2) plasticity through FESystem: init_state, load history, commit_state once per converged step
    E, sy, H, A = 200e9, 250e6, 5e9, 1.0e-4
    mesh = Mesh(nodes=np.array([[0.0, 0.0], [1.0, 0.0]]), elements=np.array([[0, 1]], dtype=int), dim=2)
    fes = FESystem(mesh, elmod.TrussPlastic2D())
    fes.fix_dofs([0], [0, 1]); fes.fix_dofs([1], [1])
    mat = (PlasticMaterial1D(E=E, sigma_y=sy, H=H), A)
    peak = 1.8 * sy
    fes.add_nodal_force([1], 0, peak * A)
    fes.init_state()
    load = np.concatenate([np.linspace(0, 1, 41), np.linspace(1, 0, 41)[1:]])
    _, Uh = nls.solve_nonlinear_static(fes, mat, load_factors=load, tol=1e-9, max_iter=50)
    eps = Uh[:, 2]
    e_peak = peak / E + (peak - sy) / H
    ep_ref = (peak - sy) / H
    num("cnlFesPeakErr", sci(abs(eps[40] - e_peak) / e_peak))
    num("cnlFesSetErr", sci(abs(eps[-1] - ep_ref) / ep_ref))
    num("cnlFesSet", f"{eps[-1] * 1e3:.3f}")
    print(f"drivers: load control delta {d_fe*1e3:.4f} mm vs {d_ref*1e3:.4f} mm; FESystem plastic peak err {abs(eps[40]-e_peak)/e_peak:.1e}, "
          f"permanent set {eps[-1]:.4e} vs {ep_ref:.4e}", flush=True)


# ------------------------------------------------------------------------------------------ (F) elastica
def exp_shapes():
    """Cantilever under a dead tip force PL^2/EI = 1, 4 and 10: chain of 40 corotational beams against the elastica; sketch of the element."""
    from scipy.integrate import solve_bvp, cumulative_trapezoid
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]
    p = np.array([[0, 0], [3, 0]]); q = np.array([[0.9, 1.0], [3.35, 2.6]]); c = q[1] - q[0]; al = np.arctan2(c[1], c[0]); L = np.hypot(*c); R = np.array([[np.cos(al), -np.sin(al)], [np.sin(al), np.cos(al)]]); s = np.linspace(0, 1, 60); w = 0.95 * s * (1 - s) ** 2 + 0.6 * s ** 2 * (1 - s); mid = q[0] + (np.c_[s * L, 1.5 * w]) @ R.T
    a.plot(*p.T, color=pal.STEEL, lw=9, solid_capstyle="round"); a.plot(*mid.T, color=pal.UPPER, lw=9, solid_capstyle="round"); a.plot(*q.T, "--", color=pal.INK, lw=1.3); a.plot(*np.r_[p, q].T, "o", color=pal.INK, ms=7, zorder=5)
    t = np.linspace(0, al, 30); a.plot([q[0, 0], q[0, 0] + 1.5], [q[0, 1]] * 2, ":", color=pal.INK); a.plot(q[0, 0] + 1.2 * np.cos(t), q[0, 1] + 1.2 * np.sin(t), color=pal.FRAME, lw=2); a.text(q[0, 0] + 1.35, q[0, 1] + 0.3, "$\\alpha$", color=pal.FRAME, fontsize=16)
    a.text(1.5, -0.42, "at the start", ha="center"); a.text(1.35, 2.35, "now: bent, turned\nand stretched", ha="center"); a.text(3.45, 1.75, "chord", ha="center"); a.annotate("", (3.0, 2.2), (3.35, 1.95), arrowprops=dict(arrowstyle="-|>", color=pal.INK)); a.set(aspect="equal", xlim=(-0.4, 4.1), ylim=(-0.7, 3.2), title="Corotational element"); a.axis("off"); a = ax[1]; err = []
    for P, col in ((1, BLUE), (4, GOLD), (10, RED)):
        x = np.linspace(0, 1, 400); y = np.vstack([np.minimum(P / 2, 1.3) * (1 - (1 - x) ** 2), np.minimum(P, 2.6) * (1 - x)]); o = solve_bvp(lambda t, y: np.vstack([y[1], -P * np.cos(y[0])]), lambda l, r_: np.array([l[0], r_[1]]), x, y, tol=1e-9, max_nodes=100000); assert o.success
        ss = np.linspace(0, 1, 20001); ph = o.sol(ss)[0]; X, Y = cumulative_trapezoid(np.cos(ph), ss, initial=0), cumulative_trapezoid(np.sin(ph), ss, initial=0)
        f = FESystem(Mesh(nodes=np.c_[np.linspace(0, 1, 41), np.zeros(41)], elements=np.c_[np.arange(40), np.arange(1, 41)], dim=1), elmod.Beam2DCorotational()); f.fix_dofs([0], [0, 1, 2]); f.add_nodal_force([40], 1, float(P)); _, U = nls.solve_nonlinear_static(f, (1.0, 1e5, 1.0), load_factors=np.linspace(0.05, 1, 20), tol=1e-8, max_iter=50)
        u = U[-1].reshape(-1, 3); a.plot(np.linspace(0, 1, 41)[::2] + u[::2, 0], u[::2, 1], "o", mfc="none", color=col, ms=5); a.plot(X, Y, color=col, label="$PL^2/EI=%d$" % P); err.append(np.hypot(1 + u[-1, 0] - X[-1], u[-1, 1] - Y[-1])); ang = np.degrees(ph[-1])
    a.plot([0, 1], [0, 0], color=GREY, lw=3); a.set(aspect="equal", xlabel="$x/L$", ylabel="$y/L$", title="Cantilever: elastica (lines), 40 elements", xlim=(-0.02, 1.05), ylim=(-0.05, 0.9)); a.legend(loc="upper left"); save(fig, "ch05_corot.pdf")
    num("cnlShapeErr", sci(max(err))); num("cnlShapeAngle", f"{ang:.0f}"); print("elastica shapes: tip errors", err, "angle", ang)


def exp_elastica():
    """Cantilever with a dead tip load, PL^2/EI = 1: corotational beam chain against the elastica ODE."""
    from scipy.integrate import solve_bvp, cumulative_trapezoid
    E, A, I, L, P = 1.0, 1.0e5, 1.0, 1.0, 1.0          # EA large: the elastica rod is inextensible
    s = np.linspace(0, L, 400)
    sol = solve_bvp(lambda t, y: np.vstack([y[1], (P / (E * I)) * np.cos(y[0])]),
                    lambda ya, yb: np.array([ya[0], yb[1]]), s, np.zeros((2, s.size)), tol=1e-12, max_nodes=100000)
    assert sol.success
    ss = np.linspace(0, L, 20001)
    phi = sol.sol(ss)[0]
    w_ref = abs(cumulative_trapezoid(np.sin(phi), ss, initial=0.0)[-1]) / L
    sh_ref = 1.0 - cumulative_trapezoid(np.cos(phi), ss, initial=0.0)[-1] / L
    num("cnlElasticaRef", f"{w_ref:.6f}")
    num("cnlElasticaAxial", "$10^{%d}$" % int(round(np.log10(E * A * L ** 2 / (E * I)))))   # EA L^2 / EI of the chain
    num("cnlElasticaTipAngle", f"{abs(np.degrees(sol.sol(L)[0])):.0f}")      # tip rotation of the reference, degrees
    num("cnlElasticaShortRef", f"{sh_ref:.6f}")
    rows = []
    for ne in (10, 20, 40):
        x = np.linspace(0, L, ne + 1).reshape(-1, 1)
        mesh = Mesh(nodes=np.hstack([x, np.zeros_like(x)]),
                    elements=np.array([[i, i + 1] for i in range(ne)], dtype=int), dim=1)
        fes = FESystem(mesh, elmod.Beam2DCorotational())
        fes.fix_dofs([0], [0, 1, 2])
        fes.add_nodal_force([ne], 1, P)
        _, U = nls.solve_nonlinear_static(fes, (E, A, I), load_factors=np.linspace(0.05, 1.0, 20), tol=1e-8, max_iter=50)
        w, sh = U[-1, ne * 3 + 1] / L, -U[-1, ne * 3] / L
        ew, es = abs(w - w_ref) / w_ref, abs(sh - sh_ref) / sh_ref
        rows.append((ne, w, sh, ew, es))
        nm = {10: "Ten", 20: "Twenty", 40: "Forty"}[ne]
        num(f"cnlEl{nm}W", sci(ew)); num(f"cnlEl{nm}S", sci(es))
        print(f"elastica n={ne}: w/L {w:.6f} (ref {w_ref:.6f}) err {ew:.1e}; shortening/L {sh:.6f} (ref {sh_ref:.6f}) err {es:.1e}", flush=True)
    with open(os.path.join(TAB, "ch05_elastica.tex"), "w") as fh:
        fh.write("\\begin{tabular}{rrrrr}\n\\toprule\nelements & $w/L$ & shortening$/L$ & error in $w$ & error in shortening \\\\\n\\midrule\n")
        for ne, w, sh, ew, es in rows:
            fh.write(f"{ne} & {w:.6f} & {sh:.6f} & {sci(ew)} & {sci(es)} \\\\\n")
        fh.write(f"reference & {w_ref:.6f} & {sh_ref:.6f} & -- & -- \\\\\n\\bottomrule\n\\end{{tabular}}\n")



# ------------------------------------------------------------------------------------------ (G) geometry of the running example
def fig_truss_geometry():
    """The model problem, solved: positions of the apex and the load, with the straight line of a linear analysis."""
    a, h0 = A_HALF, H0; ds = h0 * (3 - np.sqrt(3)) / 3; Pm = P_cf(ds); k0 = 2 * E_ * A_ * h0 ** 2 / L0 ** 3
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained", width_ratios=[1.15, 1]); q = ax[0]
    for d, col, lw in ((2 * h0, pal.PLATE, 5), (h0, pal.LOWER, 5), (ds, pal.PINK, 5), (0.0, pal.UPPER, 9)):
        q.plot([-a, 0, a], [0, h0 - d, 0], color=col, lw=lw, solid_joinstyle="round"); q.plot([0], [h0 - d], "o", color=pal.INK, ms=6, zorder=5)
    for x in (-a, a):
        q.add_patch(plt.Polygon([[x, 0], [x - 0.07, -0.03], [x + 0.07, -0.03]], fc=pal.STEEL, ec=pal.INK, zorder=4))
    q.annotate("", (0, h0 + 0.008), (0, h0 + 0.075), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=3, mutation_scale=20)); q.text(0.06, h0 + 0.045, "load $P$", color=pal.LOAD, va="center")
    for d, y, s in ((0, 0.128, "start"), (ds, 0.081, "largest load"), (h0, 0.017, "flat, $P=0$"), (2 * h0, -0.125, "mirrored, $P=0$")):
        q.text(-0.62 if d < h0 else 0.0, 0.078 if d == 0 else (0.012 if d == h0 else (-0.128 if d > h0 else 0)), s if d != ds else "", ha="center", va="bottom" if d < 2 * h0 else "top")
    q.annotate("largest load", (0.32, (h0 - ds) * 0.68), (0.72, 0.1), ha="center", arrowprops=dict(arrowstyle="-|>", color=pal.INK)); q.annotate("", (-1, -0.17), (0, -0.17), arrowprops=dict(arrowstyle="<->", color=pal.INK)); q.text(-0.5, -0.176, "$a=1$ m", ha="center", va="top")
    q.annotate("", (1.12, 0), (1.12, h0), arrowprops=dict(arrowstyle="<->", color=pal.INK, shrinkA=0, shrinkB=0)); q.text(1.15, h0 / 2, "$h_0$", va="center"); q.set(xlim=(-1.15, 1.3), ylim=(-0.21, 0.19), title="Positions of the bars (height enlarged)"); q.axis("off")
    d = np.linspace(0, 2 * h0, 400); q = ax[1]; q.plot(d / h0, P_cf(d) / 1e3, color=BLUE, label="truss"); u = np.linspace(0, 0.32 * h0, 2); q.plot(u / h0, k0 * u / 1e3, "--", color=GREY, label="linear analysis"); q.plot([ds / h0], [Pm / 1e3], "o", color=RED, ms=8); q.annotate("limit point", (ds / h0, Pm / 1e3), (0.8, 21), color=RED, arrowprops=dict(arrowstyle="-|>", color=RED)); q.axhline(0, color="k", lw=0.8)
    q.set(xlabel="apex deflection $\\delta/h_0$", ylabel="load $P$ (kN)", title="Load of the truss", ylim=(-19, 27)); q.legend(loc="lower left"); save(fig, "ch05_model.pdf")
    from scipy.optimize import brentq
    num("cnlTrussRise", f"{h0/a:.1f}"); num("cnlLinShare", f"{100 * Pm / k0 / ds:.0f}"); num("cnlTwiceLin", f"{100 * (2 * Pm / k0) / h0:.0f}"); d8 = brentq(lambda v: P_cf(v) - 0.8 * Pm, 0, ds); num("cnlLinEighty", f"{100 * (1 - 0.8 * Pm / k0 / d8):.0f}")
    f, cd = truss(); f.add_nodal_force([1], 1, -0.9 * Pm); _, U = nls.solve_nonlinear_static(f, (E_, A_), n_steps=6, tol=1e-12); R = np.asarray(f.assemble_internal_force(U[-1], (E_, A_)))
    num("cnlModDefl", f"{-U[-1, 3] * 1e3:.2f}"); num("cnlModRest", sci(max(np.abs(R[2:4] - [0, -0.9 * Pm]).max() / (0.9 * Pm), 1e-17))); num("cnlModErr", sci(abs(P_cf(-U[-1, 3]) / (0.9 * Pm) - 1))); num("cnlModReact", sci(abs(R[1] + R[5] - 0.9 * Pm) / Pm)); num("cnlModH", f"{abs(R[0]) / 1e3:.0f}")


# ------------------------------------------------------------------------------------------ (H) defaults of the Newton settings
def tab_options():
    """Defaults of the shared Newton settings in the four solution methods, read from the function signatures."""
    import inspect
    names = ["solve_nonlinear_static", "solve_nonlinear_displacement_control", "solve_nonlinear_arc_length", "solve_nonlinear_koiter_newton"]
    def default(n, k):
        g = getattr(nls, n)
        while hasattr(g, "__wrapped__"):
            g = g.__wrapped__
        return inspect.signature(g).parameters[k].default
    def pw(x):
        return "$10^{%d}$" % int(round(np.log10(x)))
    rows = [("residual tolerance (see caption)", [pw(default(n, "tol")) for n in names]),
            ("maximum iterations per step", [str(default(n, "max_iter")) for n in names])]
    with open(os.path.join(TAB, "ch05_options.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lcccc}\n\\toprule\nsetting & load control & displacement control & arc length & Koiter--Newton \\\\\n\\midrule\n")
        for lab, v in rows:
            fh.write(lab + " & " + " & ".join(v) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print("options defaults:", rows, flush=True)


# ------------------------------------------------------------------------------------------ (I) neo-Hookean small-strain limit
def exp_hyper():
    """Tangent of Tet4NeoHookean at zero displacement against the stiffness of the linear tetrahedron (same E, nu)."""
    from fea_engine.material import NeoHookeanMaterial, Material, D_solid3d
    X = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    E, nu = 210e9, 0.3
    K_nh = elmod.Tet4NeoHookean().tangent_stiffness(X, np.zeros(12), NeoHookeanMaterial(E=E, nu=nu))
    K_lin = elmod.Tet4Solid3D().stiffness(X, D_solid3d(Material(E=E, nu=nu)))
    err = np.linalg.norm(K_nh - K_lin) / np.linalg.norm(K_lin)
    num("cnlNHSmallStrain", sci(err))
    print(f"neo-Hookean small-strain limit: |K_nh - K_lin|/|K_lin| = {err:.1e}", flush=True)


# ------------------------------------------------------------------------------------------ (J) arc-length radius
def exp_radius():
    """Arc length on the truss for several radii: follows the curve, fails, or converges far beyond it."""
    rows = {"follows": [], "fails": [], "far": []}
    for dL in (0.01, 0.05, 0.1, 0.2, 0.4):
        f, cd = truss(); f.add_nodal_force([1], 1, -1.0)
        n = int(round(0.7 / dL)) + 5
        try:
            l_, U_ = nls.solve_nonlinear_arc_length(f, (E_, A_), delta_L=dL, n_steps=n, tol=1e-10, max_iter=60)
        except RuntimeError:
            rows["fails"].append(dL); continue
        d_ = -U_[:, cd]
        ok = (d_ <= 2.0 * H0).sum() >= 3 and np.max(np.abs(l_ - P_cf(d_))) / np.abs(l_).max() < 1e-8
        rows["follows" if ok else "far"].append(dL)
    fmt = lambda xs: " and ".join(f"{x:g}" for x in xs) + " m"
    num("cnlALradFollow", fmt(rows["follows"])); num("cnlALradFail", fmt(rows["fails"])); num("cnlALradFar", fmt(rows["far"]))
    print("arc-length radius:", rows, flush=True)

# ------------------------------------------------------------------------------------------ (F) nonlinear transient response
TR_CODE = """import numpy as np
from fea_engine import elements as elmod
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem
from fea_engine.loads import LoadPattern, TimeHistoryLoad
from fea_engine.damping import RayleighDamping
from fea_engine import nonlinear_solver as nls

E, A, h0, rho = 210e9, 2e-4, 0.10, 7850.0
L0 = np.hypot(1.0, h0)
mesh = Mesh(nodes=np.array([[-1.0, 0.0], [0.0, h0], [1.0, 0.0]]),
            elements=np.array([[0, 1], [1, 2]]), dim=2)
fes = FESystem(mesh, elmod.TrussTL2D())
fes.fix_dofs([0, 2], [0, 1])
fes.assemble_mass(rho * np.eye(2), thickness=A)            # consistent mass
fes.assemble_damping(RayleighDamping(alpha=0.0, beta=0.0))   # no damping
fes.assemble_stiffness((E, A))
free = np.asarray(fes.free_dofs)
w2 = np.linalg.eigvals(np.linalg.solve(fes.M[np.ix_(free, free)], fes.K[np.ix_(free, free)])).real
T = 2 * np.pi / np.sqrt(w2.min())                          # period of the vertical vibration of the apex
P_dyn = 8 / 27 * E * A * h0**3 / L0**3                     # critical step load from the energy argument

pattern = LoadPattern(node_ids=np.array([1]), dof_index=1)
for frac in (0.95, 1.05):
    load = TimeHistoryLoad(pattern=pattern, time_fn=lambda t, P=frac * P_dyn: -P)
    t, U = nls.solve_nonlinear_transient(fes, (E, A), load, 3 * T, T / 200, tol=1e-9, max_iter=50)
    d = -U[:, 3]                                           # apex deflection history
    print(f"step load {frac:.2f} P_dyn: largest deflection {1e3 * d.max():.2f} mm,",
          "snaps through" if d.max() > h0 else "stays on the first branch")
"""


def exp_transient():
    import io, contextlib
    from scipy.optimize import brentq
    from fea_engine.loads import LoadPattern, TimeHistoryLoad
    from fea_engine.damping import RayleighDamping
    rho = 7850.0
    c = E_ * A_ / L0 ** 3
    dpk = H0 * (3 - np.sqrt(3)) / 3
    Pmax = P_cf(dpk)
    Pdyn = 8.0 / 27.0 * c * H0 ** 3
    W = lambda d: c * (H0 ** 2 * d ** 2 - H0 * d ** 3 + d ** 4 / 4)       # strain energy of the truss at apex deflection d
    pat = LoadPattern(node_ids=np.array([1]), dof_index=1)

    def build(lumped=False, alpha=0.0):
        f, _ = truss()
        f.assemble_mass(rho * np.eye(2), thickness=A_)
        if lumped:
            f.assemble_lumped_mass(rho * np.eye(2), thickness=A_)
        f.assemble_stiffness((E_, A_))
        f.assemble_damping(RayleighDamping(alpha=alpha, beta=0.0))
        return f

    def run(P0, Tend, dt, f=None, explicit=False, u0=None, ramp=0.0):
        f = f or build()
        load = TimeHistoryLoad(pattern=pat, time_fn=lambda t: -P0 * (min(t / ramp, 1.0) if ramp > 0 else 1.0))
        if explicit:
            return f, *nls.solve_transient_explicit_nonlinear(f, (E_, A_), load, Tend, dt, u0=u0)[::1]
        t, U = nls.solve_nonlinear_transient(f, (E_, A_), load, Tend, dt, tol=1e-9, max_iter=50, u0=u0)
        return f, t, U

    free = np.array([2, 3])
    f0 = build()
    Mf = np.asarray(f0.M)[np.ix_(free, free)]; Kf = np.asarray(f0.K)[np.ix_(free, free)]
    Tn = 2 * np.pi / np.sqrt(np.linalg.eigvals(np.linalg.solve(Mf, Kf)).real.min())
    num("cnlTrPeriod", f"{Tn * 1e3:.2f}"); num("cnlTrPdyn", f"{Pdyn:.0f}"); num("cnlTrPdynRatio", f"{Pdyn / Pmax:.3f}")
    num("cnlTrPdynDelta", f"{2 * H0 / 3 * 1e3:.1f}")

    # listing: the code of the chapter, run here
    ns = {}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(TR_CODE, "tr_listing", "exec"), ns)
    with open(os.path.join(TAB, "ch05_tr_code.py"), "w") as fh:
        fh.write(TR_CODE)
    with open(os.path.join(TAB, "ch05_tr_output.txt"), "w") as fh:
        fh.write(buf.getvalue())
    print(buf.getvalue(), end="", flush=True)
    import re as _re
    vals = _re.findall(r"largest deflection ([0-9.]+) mm", buf.getvalue())
    num("cnlTrLow", vals[0]); num("cnlTrHigh", vals[1])

    # (1) linear limit
    lin = []
    for fr in (1e-6, 1e-3, 1e-2):
        P0 = fr * Pmax; dt = Tn / 100
        f, t, U = run(P0, 4 * Tn, dt)
        f2 = build()
        load = TimeHistoryLoad(pattern=pat, time_fn=lambda t, P0=P0: -P0)
        t2, U2 = f2.solve_transient_implicit(load, 4 * Tn, dt)
        lin.append(np.abs(U - U2).max() / np.abs(U2).max())
    for k, v in zip("ABC", lin):
        num("cnlTrLin" + k, sci(v))
    # (2) energy
    en = []
    for n in (20, 50, 100):
        dt = Tn / n; d0 = 0.3 * H0; u0 = np.zeros(6); u0[3] = -d0
        f, t, U = run(0.0, 20 * Tn, dt, u0=u0)
        Fint = np.array([np.asarray(f.assemble_internal_force(u, (E_, A_)))[free] for u in U])
        Acc = -np.linalg.solve(Mf, Fint.T).T
        V = np.zeros_like(Acc)
        for k in range(len(U) - 1):
            V[k + 1] = V[k] + 0.5 * dt * (Acc[k] + Acc[k + 1])
        Etot = 0.5 * np.einsum("ti,ij,tj->t", V, Mf, V) + W(-U[:, 3])
        en.append(np.abs(Etot - W(d0)).max() / W(d0))
    for k, v in zip("ABC", en):
        num("cnlTrEn" + k, sci(v))
    # (3) dynamic snap-through: bisection on the step load
    errs = []
    for n in (50, 100, 200, 400):
        dt = Tn / n
        lo, hi = 0.5 * Pdyn, Pmax
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            f, t, U = run(mid, 6 * Tn, dt)
            if (-U[:, 3]).max() > H0: hi = mid
            else: lo = mid
        errs.append(abs(hi - Pdyn) / Pdyn)
        print(f"bisection dt=T/{n}: P_crit {hi:.2f} closed {Pdyn:.2f} err {errs[-1]:.1e}", flush=True)
    for k, v in zip("ABCD", errs):
        num("cnlTrCrit" + k, sci(v))
    # (4) explicit: lumped limit, amplitude, stability
    fl = build(lumped=True)
    Ml = np.asarray(fl.M_lumped)[np.ix_(free, free)]
    dtl = 2 / np.sqrt(np.linalg.eigvals(np.linalg.solve(Ml, Kf)).real.max())
    dtc = fl.critical_timestep()
    num("cnlTrDtLumped", f"{dtl * 1e6:.0f}"); num("cnlTrDtConsistent", f"{dtc * 1e6:.0f}"); num("cnlTrDtRatio", f"{dtl / dtc:.1f}")
    P0 = 0.5 * Pdyn
    turn = brentq(lambda d: W(d) - P0 * d, 1e-6, 2 * H0 / 3 * 0.999)
    amp = {}
    for fac in (0.9, 0.99, 1.01, 1.1):
        u0 = np.zeros(6); u0[2] = 1e-8
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f, t, U = run(P0, 3 * Tn, fac * dtl, f=build(lumped=True), explicit=True, u0=u0)
        amp[fac] = np.abs(U[:, 3]).max()
    num("cnlTrExAmp", sci(abs(amp[0.99] - turn) / turn))
    num("cnlTrExBlow", f"{amp[1.01]:.2f}" if np.isfinite(amp[1.01]) else "not finite")
    num("cnlTrExBlowRatio", f"{amp[1.01] / turn:.0f}")
    num("cnlTrExTurn", f"{turn * 1e3:.2f}")
    num("cnlTrExBlowTen", "not a number" if not np.isfinite(amp[1.1]) else f"{amp[1.1]:.1e}")
    # (5) implicit at large steps
    big = {}
    for fac in (10, 50):
        u0 = np.zeros(6); u0[2] = 1e-8
        f, t, U = run(P0, 3 * Tn, fac * dtc, u0=u0)
        big[fac] = np.abs(U[:, 3]).max()
    ref = np.abs(run(P0, 3 * Tn, 1.1 * dtl, u0=u0)[2][:, 3]).max()
    num("cnlTrImpTen", f"{100 * (big[10] / ref - 1):.1f}"); num("cnlTrImpFifty", f"{100 * (big[50] / ref - 1):.1f}")
    num("cnlTrImpTenFac", f"{dtc * 10 / dtl:.1f}"); num("cnlTrImpFiftyFac", f"{dtc * 50 / dtl:.0f}")
    # (6) displacement control in time
    def dcrun(Tramp, alpha):
        f = build(alpha=alpha)
        tgt = lambda tt: -2 * H0 * min(tt / Tramp, 1.0)
        return nls.solve_transient_displacement_control(f, (E_, A_), 3, tgt, Tramp, Tramp / 800, tol=1e-9, max_iter=50)
    dcerr = {}
    for lab, Tr, al in (("Fast", 0.5 * Tn, 0.0), ("Med", 2 * Tn, 0.0), ("Slow", 500 * Tn, 2 * 0.9 * 2 * np.pi / Tn)):
        t, U, R = dcrun(Tr, al)
        d = -U[:, 3]
        m = (d <= 1.2 * dpk) & (d > 1e-4)
        dcerr[lab] = np.max(np.abs(-R[m] - P_cf(d[m]))) / Pmax
        num("cnlTrDc" + lab, sci(dcerr[lab]))
    # table
    with open(os.path.join(TAB, "ch05_transient.tex"), "w") as fh:
        fh.write("\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}p{0.19\\linewidth}>{\\raggedright\\arraybackslash}p{0.24\\linewidth}X@{}}\n\\toprule\n")
        fh.write("check & reference & measured \\\\\n\\midrule\n")
        fh.write(f"linear limit & linear Newmark of Chapter~\\ref{{ch:dyn}} on dynamics & relative difference {sci(lin[0])}, {sci(lin[1])} and {sci(lin[2])} at loads of $10^{{-6}}$, $10^{{-3}}$ and $10^{{-2}}$ of $P_{{max}}$ \\\\\n")
        fh.write(f"energy & initial strain energy, release from $0.3\\,h_0$, 20 periods & largest relative deviation {sci(en[0])}, {sci(en[1])} and {sci(en[2])} at $\\Delta t=T/20$, $T/50$ and $T/100$ \\\\\n")
        fh.write(f"dynamic snap-through & closed-form step load $P_{{dyn}}$ of equation~\\eqref{{eq:nl-pdyn}} & relative error of the critical step load {sci(errs[0])}, {sci(errs[1])}, {sci(errs[2])} and {sci(errs[3])} at $\\Delta t=T/50$, $T/100$, $T/200$ and $T/400$ \\\\\n")
        fh.write(f"explicit amplitude & turning point of the energy argument & relative error {sci(abs(amp[0.99] - turn) / turn)} at $0.99$ times the lumped limit \\\\\n")
        fh.write(f"explicit stability & $2/\\omega_{{max}}$ of the lumped system & largest deflection {amp[0.9]*1e3:.2f} mm at $0.9$ and {amp[0.99]*1e3:.2f} mm at $0.99$ times the limit; {'not finite' if not np.isfinite(amp[1.01]) else f'{amp[1.01]:.2f} m'} at $1.01$ times \\\\\n")
        fh.write(f"displacement control & equation~\\eqref{{eq:nl-vm}} & error relative to $P_{{max}}$ {sci(dcerr['Fast'])} and {sci(dcerr['Med'])} for ramps of $T/2$ and $2T$ (undamped), {sci(dcerr['Slow'])} for a ramp of $500\\,T$ with heavy damping \\\\\n")
        fh.write("\\bottomrule\n\\end{tabularx}\n")
    # ---- figures
    import warnings, re as _re2
    mapex = float(np.asarray(f0.M)[3, 3]); wlin = 2 * np.pi / Tn; du = 2 * H0 / 3
    Kt = lambda d: c * (2 * H0 ** 2 - 6 * H0 * d + 3 * d ** 2)            # tangent stiffness of the apex
    dtreg = 2 * np.sqrt(mapex / (-Kt(H0)))                                # K_eff > 0 for dt below this
    num("cnlTrRegDt", f"{dtreg / Tn:.2f}")
    # Figure A: why a dynamic step is regular
    dtA = Tn / 4; a0 = 4 / dtA ** 2; Pt = 1.1 * Pmax
    dd = np.linspace(0, 2 * H0, 500)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained")
    ax[0].plot(dd / H0, P_cf(dd) / Pmax, "k", lw=1); ax[0].axhline(Pt / Pmax, color=RED, lw=0.9)
    x = 0.0; xs = [x]
    for _ in range(3):
        xn = x + (Pt - P_cf(x)) / Kt(x)
        ax[0].plot([x / H0, xn / H0], [P_cf(x) / Pmax, Pt / Pmax], color=BLUE, lw=0.9)
        ax[0].plot([x / H0, x / H0], [Pt / Pmax, P_cf(x) / Pmax], color=BLUE, lw=0.6, ls=":")
        x = xn; xs.append(x)
    ax[0].plot(np.array(xs)[:-1] / H0, [P_cf(v) / Pmax for v in xs[:-1]], "o", ms=3, color=BLUE)
    ax[0].set_xlim(-0.05, 2.05); ax[0].set_ylim(-1.1, 1.4)
    ax[0].set_xlabel("apex deflection $\\delta/h_0$"); ax[0].set_ylabel("force / $P_{max}$")
    ax[0].text(1.05, Pt / Pmax + 0.05, "load $1.1\\,P_{max}$", color=RED)
    ax[0].set_title("Static: no solution nearby")
    Feff = lambda d: P_cf(d) + a0 * mapex * d
    tgt = 2 * Pt                                                          # step load plus the inertia of the state at rest
    ax[1].plot(dd / H0, Feff(dd) / Pmax, "k", lw=1); ax[1].axhline(tgt / Pmax, color=RED, lw=0.9)
    x = 0.0; its = [x]
    for _ in range(8):
        r = Feff(x) - tgt; xn = x - r / (Kt(x) + a0 * mapex)
        ax[1].plot([x / H0, xn / H0], [Feff(x) / Pmax, tgt / Pmax], color=BLUE, lw=0.9)
        ax[1].plot([x / H0, x / H0], [tgt / Pmax, Feff(x) / Pmax], color=BLUE, lw=0.6, ls=":")
        x = xn; its.append(x)
        if abs(r) < 1e-9 * tgt: break
    ax[1].plot(np.array(its)[:-1] / H0, [Feff(v) / Pmax for v in its[:-1]], "o", ms=3, color=BLUE)
    ax[1].set_xlim(-0.02, 0.62); ax[1].set_ylim(-0.2, 4.4)
    ax[1].set_xlabel("apex deflection $\\delta/h_0$"); ax[1].set_ylabel("internal + inertia force / $P_{max}$")
    ax[1].set_title("One time step, $\\Delta t=T/4$")
    save(fig, "ch05_tr_regularisation.pdf")
    ffA = build()
    ldA = TimeHistoryLoad(pattern=pat, time_fn=lambda t: -Pt)
    tA, UA = nls.solve_nonlinear_transient(ffA, (E_, A_), ldA, dtA, dtA, tol=1e-12, max_iter=50)
    num("cnlTrRegIters", len(its) - 1)
    num("cnlTrRegDelta", f"{its[-1] / H0:.3f}")
    num("cnlTrRegCheck", sci(abs(-UA[1, 3] - its[-1]) / its[-1]))
    # Figure B: time history, energy barrier, phase portrait
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained")
    for fr, col in ((0.95, GREY), (1.05, RED)):
        ff, t, U = run(fr * Pdyn, 3 * Tn, Tn / 200)
        ax[0].plot(t / Tn, -U[:, 3] / H0, color=col, label=f"{fr:.2f} $P_{{dyn}}$")
    ax[0].axhline(1.0, color="k", ls=":", lw=0.8); ax[0].text(2.95, 1.04, "flat", ha="right"); ax[0].set(ylim=(-0.1, 3.9), title="Below and above $P_{dyn}$")
    ax[0].set_xlabel("time $t/T$"); ax[0].set_ylabel("apex deflection $\\delta/h_0$"); ax[0].legend(loc="upper right")
    dd = np.linspace(0, 1.3 * H0, 500)
    for fr, col in ((0.9, BLUE), (1.0, GOLD), (1.1, RED)):
        ax[1].plot(dd / H0, (W(dd) - fr * Pdyn * dd) / (Pdyn * H0), color=col, label=f"{fr:.1f} $P_{{dyn}}$")
    ax[1].axhline(0, color="k", lw=0.8, ls=":"); ax[1].axvline(du / H0, color=GREY, ls=":", lw=0.8)
    ax[1].text(du / H0 + 0.03, -0.72, "$\\delta_u$", color=GREY); ax[1].set(ylim=(-1.15, 0.12), title="Energy barrier")
    ax[1].set_xlabel("apex deflection $\\delta/h_0$"); ax[1].set_ylabel("$(W-P_0\\delta)/(P_{dyn}h_0)$"); ax[1].legend(loc="lower left")
    for fr, col in ((0.8, BLUE), (0.95, GREY), (1.0, GOLD), (1.05, RED)):
        P0_ = fr * Pdyn; V = lambda d, P0_=P0_: W(d) - P0_ * d
        if fr < 1.0:
            dmax = brentq(V, 1e-4, du); dm = np.linspace(0, dmax, 800)
            vv = np.sqrt(np.maximum(-2 * V(dm) / mapex, 0))
            ax[2].plot(dm / H0, vv / (wlin * H0), color=col, lw=1); ax[2].plot(dm / H0, -vv / (wlin * H0), color=col, lw=1)
        else:
            d_ = np.linspace(0, 1.45 * H0, 2000); ke = -V(d_)
            vv = np.sqrt(np.where(ke >= 0, 2 * ke / mapex, np.nan))
            ax[2].plot(d_ / H0, vv / (wlin * H0), color=col, lw=1); ax[2].plot(d_ / H0, -vv / (wlin * H0), color=col, lw=1)
    for fr in (0.95, 1.05):
        ff, t, U = run(fr * Pdyn, 3 * Tn, Tn / 200)
        ax[2].plot((-U[:, 3])[::6] / H0, (-np.gradient(U[:, 3], t))[::6] / (wlin * H0), ".", ms=2, color="k")
    ax[2].set_xlabel("apex deflection $\\delta/h_0$"); ax[2].set_ylabel("velocity $\\dot\\delta/(\\omega h_0)$")
    ax[2].set_xlim(-0.02, 1.45); ax[2].set_ylim(-0.55, 0.55); ax[2].set_title("Phase plane")
    save(fig, "ch05_transient.pdf")
    # Figure D: error against the step, and Newton iterations per step
    ex, im = [], []
    for fac in (0.05, 0.1, 0.2, 0.5, 0.9, 0.99, 1.01, 1.1, 1.5):
        u0 = np.zeros(6); u0[2] = 1e-8
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ff, t, U = run(P0, 3 * Tn, fac * dtl, f=build(lumped=True), explicit=True, u0=u0)
        amx = np.abs(U[:, 3]).max(); ex.append((fac, abs(amx - turn) / turn if np.isfinite(amx) else np.nan))
    for fac in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20):
        ff, t, U = run(P0, 3 * Tn, fac * dtl); amx = np.abs(U[:, 3]).max(); im.append((fac, abs(amx - turn) / turn))
    cnt = []
    for n in (200, 100, 50, 25, 10, 5):
        ff = build(); ld = TimeHistoryLoad(pattern=pat, time_fn=lambda t: -1.05 * Pdyn)
        bf = io.StringIO()
        with contextlib.redirect_stdout(bf):
            nls.solve_nonlinear_transient(ff, (E_, A_), ld, 3 * Tn, Tn / n, tol=1e-9, max_iter=50, verbose=True)
        HH = {}
        for ln in bf.getvalue().splitlines():
            mm = _re2.match(r"\s*step\s+(\d+)\s+it\s+(\d+)\s+\|R\|=([0-9.e+-]+)", ln)
            if mm: HH.setdefault(int(mm.group(1)), []).append(float(mm.group(3)))
        k = np.array([len(v) - 1 for v in HH.values()]); cnt.append((1.0 / n, k.mean(), k.max()))
    cnt = np.array(cnt)
    num("cnlTrItSmall", int(cnt[2, 2])); num("cnlTrItMean", f"{cnt[-1, 1]:.1f}"); num("cnlTrItMax", int(cnt[-1, 2]))
    num("cnlTrItBigDt", f"{cnt[-1, 0]:.1f}")
    e_ = np.array(ex); i_ = np.array(im)
    num("cnlTrImpErrTwenty", sci(i_[-1, 1])); num("cnlTrImpErrOne", sci(i_[4, 1])); num("cnlTrExpErrLim", sci(e_[5, 1]))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained")
    ok = np.isfinite(e_[:, 1]) & (e_[:, 1] < 2)
    ax[0].loglog(e_[ok, 0], np.maximum(e_[ok, 1], 1e-8), "o-", ms=5, color=BLUE, label="explicit")
    ax[0].loglog(e_[~ok, 0], np.full((~ok).sum(), 3.0), "x", color=BLUE, ms=6, label="explicit, diverged")
    ax[0].loglog(i_[:, 0], np.maximum(i_[:, 1], 1e-8), "s-", ms=5, color=RED, label="implicit")
    ax[0].axvline(1.0, color="k", ls=":", lw=0.8); ax[0].set(ylim=(5e-7, 3e3), title="Error of the largest deflection")
    ax[0].axvline(dtc / dtl, color=GREY, ls=":", lw=0.8)
    ax[0].set_xlabel("time step / lumped explicit limit"); ax[0].set_ylabel("relative error"); ax[0].legend(loc="upper left")
    ax[1].semilogx(cnt[:, 0], cnt[:, 1], "o-", ms=5, color=BLUE, label="mean"); ax[1].semilogx(cnt[:, 0], cnt[:, 2], "s--", ms=5, color=RED, label="largest")
    ax[1].set_xlabel("time step $\\Delta t/T$"); ax[1].set_title("Newton iterations per step"); ax[1].legend(); ax[1].set_ylim(0, cnt[:, 2].max() + 1)
    save(fig, "ch05_tr_stepsize.pdf")


# ------------------------------------------------------------------------------------------ (K) sketches
def fig_places():
    """Four structures in which a linear analysis is not enough."""
    fig, ax = plt.subplots(1, 4, figsize=(9.8, 3.1), layout="constrained")
    a = ax[0]; s = np.linspace(0, np.pi, 80); z = 0.12 * np.sin(5 * np.linspace(0, 2 * np.pi, 200)); y = np.linspace(0, 3, 40)
    a.add_patch(plt.Rectangle((0, 0), 2, 3, fc=pal.UPPER, ec=pal.INK)); a.add_patch(matplotlib.patches.Ellipse((1, 3), 2, 0.5, fc="#9ad4ef", ec=pal.INK)); a.add_patch(matplotlib.patches.Ellipse((1, 0), 2, 0.5, fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Rectangle((0.02, 0), 1.96, 0.3, fc=pal.UPPER, ec="none"))
    for i in range(4):
        for j in range(2):
            a.add_patch(matplotlib.patches.Ellipse((0.35 + 0.44 * i, 1.0 + 0.8 * j + 0.4 * (i % 2)), 0.3, 0.62, fc=pal.PLIES[90], ec=pal.INK, lw=0.7))
    for x in (0.4, 1.0, 1.6):
        a.annotate("", (x, 3.1), (x, 3.85), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.4))
    a.set(xlim=(-0.3, 2.3), ylim=(-0.5, 4.0), title="(a) thin cylinder")
    a = ax[1]; x = np.linspace(-1.5, 1.5, 80); arc = 0.75 * (1 - (x / 1.5) ** 2); a.fill_between(x, 1.6 + arc, 1.85 + arc, color=pal.UPPER, ec=pal.INK); a.fill_between(x, 1.6 - 0.8 * arc, 1.85 - 0.8 * arc, color=pal.PINK, ec=pal.INK); a.annotate("", (0, 1.35), (0, 2.25), arrowprops=dict(arrowstyle="-|>", color=pal.INK, lw=1.8)); a.annotate("", (0, 2.65), (0, 3.6), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.4)); a.text(0.95, 2.45, "before"); a.text(0.8, 0.75, "after")
    for s in (-1, 1):
        a.add_patch(plt.Rectangle((s * 1.62 - 0.14, 1.3), 0.28, 0.85, fc=pal.STEEL, ec=pal.INK))
    a.set(xlim=(-1.9, 1.9), ylim=(-0.5, 4.0), title="(b) curved panel")
    a = ax[2]; th = np.linspace(0, 2 * np.pi, 200)
    for r_, c in ((1.55, pal.PLIES[45]), (1.25, pal.PLIES[0]), (1.12, "white")):
        a.fill(r_ * np.cos(th), 1.75 + r_ * np.sin(th), color=c, ec=pal.INK)
    for t_ in np.arange(0, 2 * np.pi, np.pi / 4):
        a.annotate("", (1.08 * np.cos(t_), 1.75 + 1.08 * np.sin(t_)), (0.45 * np.cos(t_), 1.75 + 0.45 * np.sin(t_)), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2))
    a.annotate("liner yields", (0.55, 0.67), (0, -0.2), ha="center", arrowprops=dict(arrowstyle="-|>", color=pal.INK)); a.set(xlim=(-1.8, 1.8), ylim=(-0.5, 4.0), title="(c) pressure vessel", aspect="equal")
    a = ax[3]; a.add_patch(plt.Rectangle((-1.6, 0.3), 3.2, 1.6, fc=pal.STEEL, ec=pal.INK)); a.add_patch(plt.Rectangle((-0.95, 1.0), 1.9, 0.92, fc="white", ec=pal.INK)); a.add_patch(plt.Rectangle((-1.6, 1.98), 3.2, 0.75, fc=pal.LEVER, ec=pal.INK)); a.add_patch(matplotlib.patches.Ellipse((0, 1.49), 1.35, 0.98, fc=pal.LOWER, ec=pal.INK, lw=1.4)); a.plot(0.56 * np.cos(th), 1.49 + 0.56 * np.sin(th), "--", color=pal.INK, lw=1)
    for x in (-1, 0, 1):
        a.annotate("", (x, 2.75), (x, 3.55), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.4))
    a.text(0, -0.2, "rubber ring, squeezed", ha="center"); a.set(xlim=(-1.8, 1.8), ylim=(-0.5, 4.0), title="(d) seal"); [q.axis("off") for q in ax]; save(fig, "ch05_places.pdf")


def fig_paths():
    """Four ways to follow a path (schematic); replaces ch05_snapthrough.py.  Arc length limits the displacement increment only."""
    g = lambda u: 2 * u - 2.4 * u ** 2 + 0.8 * u ** 3; u = np.linspace(0, 1.95, 300); t = np.linspace(-1.28, 1.28, 600); U, L = 1.0 + 0.95 * t ** 3 - 0.85 * t, 0.42 * t + 0.62; U, L = (U - U[0]) / (U[-1] - U[0]) * 2.0, L
    fig, ax = plt.subplots(2, 2, figsize=(9.8, 6.4), layout="constrained"); lim = dict(xlim=(-0.1, 2.15)); up = 1 - 1 / np.sqrt(6)
    a = ax[0, 0]; panel(a, "Load control: stops at the limit load"); a.plot(u, g(u), color=pal.UPPER, lw=4)
    for l in np.linspace(0.12, g(up), 5):
        x = np.interp(l, g(u[u <= up]), u[u <= up]); a.plot([-0.1, x], [l, l], color=pal.CRACK, lw=1.2); a.plot([x], [l], "o", color=pal.CRACK, ms=7)
    a.axhline(0.72, ls="--", color=pal.RED); a.text(1.0, 0.75, "higher load: no solution nearby", color=pal.RED, ha="center"); a.set(ylim=(0, 0.95), ylabel="load factor $\\lambda$", **lim)
    a = ax[0, 1]; panel(a, "Displacement control: passes it"); a.plot(u, g(u), color=pal.UPPER, lw=4)
    for x in np.linspace(0.12, 1.9, 10):
        a.plot([x, x], [0, g(x)], color=pal.LOAD, lw=1.2); a.plot([x], [g(x)], "o", color=pal.LOAD, ms=7)
    a.set(ylim=(0, 0.95), **lim)
    a = ax[1, 0]; panel(a, "Displacement control: jumps at a snap-back"); a.plot(U, L, color=pal.UPPER, lw=4); k = int(np.argmax(np.diff(U) < 0)); x = U[k]; m = int(np.flatnonzero((U[:-1] < x) & (U[1:] >= x) & (np.arange(len(U) - 1) > k + 5))[0])
    a.axvline(x, ls="--", color=pal.LOAD); a.plot([x, x], [L[k], L[m]], "o", color=pal.RED, ms=8, zorder=5); a.annotate("", (x + 0.03, L[m] - 0.02), (x + 0.03, L[k] + 0.02), arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=2.2, connectionstyle="arc3,rad=0.35")); a.text(x + 0.22, 0.5 * (L[k] + L[m]), "jump", color=pal.RED, va="center"); a.set(ylim=(0, 1.3), xlabel="displacement $u$", ylabel="load factor $\\lambda$", **lim)
    a = ax[1, 1]; panel(a, "Arc length: follows both"); a.plot(U, L, color=pal.UPPER, lw=4); w = np.r_[0, np.cumsum(np.hypot(np.diff(U), np.diff(L)))]; pts = [int(np.searchsorted(w, v)) for v in np.arange(0, w[-1], 0.27)]; a.plot(U[pts], L[pts], "o", color=pal.FRAME, ms=7)
    a.text(1.0, 0.08, "each step: $\\|\\Delta u\\|=\\Delta_L$, $\\lambda$ is free"); a.set(ylim=(0, 1.3), xlabel="displacement $u$", **lim); save(fig, "ch05_snapthrough.pdf")


def fig_return():
    """Return map: the bar in the stress-strain plane, and the radial return of the deviatoric stress."""
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained"); a = ax[0]; panel(a, "Bar: back to the yield line"); E, sy, H = 1.0, 1.0, 0.25; ET = E * H / (E + H); s = lambda e: np.where(e < sy / E, E * e, sy + ET * (e - sy / E)); e0, e1 = 1.8, 3.2
    x = np.linspace(0, 4, 200); a.plot(x, s(x), color=pal.UPPER, lw=4); s0 = float(s(np.array(e0))); st = s0 + E * (e1 - e0); s1 = float(s(np.array(e1))); a.plot([e0, e1], [s0, st], "--", color=pal.INK, lw=1.6); a.annotate("", (e1, s1), (e1, st), arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=2.6, mutation_scale=20)); a.plot([e0, e1], [s0, s1], "o", color=pal.INK, ms=8, zorder=5); a.plot([e1], [st], "s", color=pal.RED, ms=8, zorder=5)
    a.plot([e0, 3.9], [s0, s0], ":", color=pal.INK); a.text(e1 + 0.1, (st + s1) / 2, "$E\\,\\Delta\\gamma$", color=pal.RED); a.text(e1 - 0.1, st + 0.08, "trial $\\sigma^{tr}$", color=pal.RED, ha="right"); a.text(e0 - 0.05, s0 + 0.12, "last step", ha="right"); a.text(e1 + 0.12, s1 - 0.2, "new", va="center"); a.text(3.95, s0 - 0.17, "old yield stress", ha="right"); a.set(xlim=(0, 4.3), ylim=(0, 3.0), xlabel="strain $\\varepsilon$", ylabel="stress $\\sigma$")
    a = ax[1]; t = np.linspace(0, 2 * np.pi, 300); a.fill(1.5 * np.cos(t), 1.5 * np.sin(t), color=pal.PINK, alpha=0.35, ec="none"); a.fill(1.2 * np.cos(t), 1.2 * np.sin(t), color=pal.UPPER, alpha=0.65, ec=pal.INK); a.plot(1.5 * np.cos(t), 1.5 * np.sin(t), "--", color=pal.INK); d = np.array([np.cos(0.62), np.sin(0.62)]); p0 = np.array([0.55, 1.02])
    a.annotate("", 2.6 * d, (0, 0), arrowprops=dict(arrowstyle="-", ls=":", color=pal.INK)); a.annotate("", 2.55 * d, p0, arrowprops=dict(arrowstyle="-|>", color=pal.INK, lw=1.6, ls="--")); a.annotate("", 1.52 * d, 2.55 * d, arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=2.6, mutation_scale=20)); a.plot(*p0, "o", color=pal.INK, ms=8); a.plot(*(2.6 * d), "s", color=pal.RED, ms=8); a.plot(*(1.5 * d), "o", color=pal.INK, ms=8, zorder=5); a.plot(0, 0, "+", color=pal.INK, ms=10)
    a.text(2.28, 1.52, "trial $\\bm s^{tr}$".replace("\\bm ", ""), color=pal.RED); a.text(p0[0] - 0.12, p0[1] - 0.3, "last step", ha="center"); a.text(1.72, 0.72, "$3G\\,\\Delta\\gamma$", color=pal.RED); a.text(0, -0.65, "elastic", ha="center"); a.annotate("new limit", (0.75, -1.3), (1.75, -1.35), va="center", arrowprops=dict(arrowstyle="-|>", color=pal.INK)); a.set(aspect="equal", xlim=(-1.8, 3.2), ylim=(-1.75, 1.95), title="Three dimensions: along the radius"); a.axis("off"); save(fig, "ch05_return.pdf")


# ------------------------------------------------------------------------------------------ (L) convergence of Newton's method
def fig_newton():
    """One step of Newton's method on the truss (sign of equation nl-residual) and measured residuals with exact and frozen tangent."""
    ds = H0 * (3 - np.sqrt(3)) / 3; Pm = P_cf(ds); mat = (E_, A_); P = 0.9 * Pm; fes, _ = truss(); free = np.array([2, 3]); from scipy.optimize import brentq
    root = brentq(lambda d: P_cf(d) - P, 0, ds, xtol=1e-16)

    def run(frozen, n):
        u, K, e, R = np.zeros(6), None, [], []
        for _ in range(n):
            r = np.asarray(fes.assemble_internal_force(u, mat))[free] - [0, -P]; R.append(np.linalg.norm(r) / P); e.append(abs(-u[3] - root))
            K = np.asarray(fes.assemble_tangent_stiffness(u, mat))[np.ix_(free, free)] if K is None or not frozen else K; u[free] -= np.linalg.solve(K, r)
        return np.array(R), np.array(e)
    R, e = run(False, 9); Rf, ef = run(True, 40); c = E_ * A_ / L0 ** 3; k = lambda d: c * (2 * H0 ** 2 - 6 * H0 * d + 3 * d ** 2); C = abs(c * (-6 * H0 + 6 * root) / (2 * k(root))); q = 1 - k(root) / k(0.0)
    use = [i for i in range(len(e) - 1) if e[i + 1] > 1e-13 and e[i] < 0.1 * root]; ratio = e[use[-1] + 1] / e[use[-1]] ** 2; num("cnlQuadTheory", f"{C:.0f}"); num("cnlQuadMeas", f"{ratio:.0f}"); num("cnlQuadRate", f"{q:.2f}"); num("cnlQuadRateMeas", f"{ef[-1] / ef[-2]:.2f}")
    n = int(np.argmax(R < 1e-10)); num("cnlQuadIts", n); num("cnlQuadSeries", ", ".join(sci(v) for v in R[n - 4:n])); nf = int(np.argmax(run(True, 400)[0] < 1e-10)); num("cnlFrozenIts", nf); print("newton: ratio", ratio, C, "rate", ef[-1] / ef[-2], q, "its", n, nf, R)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained"); a = ax[0]; d = np.linspace(0, 0.045, 200); panel(a, "One step"); f = lambda x: P_cf(x) / Pm; a.plot(d, f(d), color=pal.UPPER, lw=4); a.axhline(0.9, ls="--", color=pal.INK); u0 = 0.008; u1 = u0 + (0.9 - f(u0)) * Pm / k(u0)
    a.plot([u0 - 0.003, u1 + 0.001], [f(u0) - 0.003 * k(u0) / Pm, 0.9 + 0.001 * k(u0) / Pm], color=pal.FRAME, lw=2.4); a.plot([u0, u0], [f(u0), 0.9], color=pal.RED, lw=2.4); a.plot([u1, u1], [f(u1), 0.9], color=pal.RED, lw=2.4); a.annotate("", (u1, 0.97), (u0, 0.97), arrowprops=dict(arrowstyle="-|>", color=pal.INK, lw=1.6)); a.text((u0 + u1) / 2, 1.0, "$\\Delta u=-r^0/K_T$", ha="center"); a.plot([u0, u1], [f(u0), f(u1)], "o", color=pal.INK, ms=8, zorder=5); a.plot([u0, u0], [0, f(u0)], ":", color=pal.INK); a.plot([u1, u1], [0, f(u1)], ":", color=pal.INK)
    a.text(u0 - 0.0008, 0.68, "$-r^0$", color=pal.RED, ha="right"); a.text(u1 + 0.0008, 0.83, "$-r^1$", color=pal.RED, va="center"); a.text(0.0445, 0.83, "load", ha="right"); a.annotate("tangent $K_T$", (0.0125, 0.62), (0.021, 0.42), color=pal.FRAME, arrowprops=dict(arrowstyle="-|>", color=pal.FRAME)); a.text(0.0445, 1.03, "internal force", ha="right"); a.set_xticks([u0, u1], ["$u^0$", "$u^1$"]); a.set(ylim=(0, 1.15), xlim=(0, 0.045), ylabel="force")
    a = ax[1]; a.semilogy(np.arange(n + 1), np.maximum(R[:n + 1], 1e-16), "o-", color=BLUE, label="tangent renewed"); a.semilogy(np.arange(len(Rf)), Rf, "s-", ms=4, color=RED, label="tangent of the start kept"); a.set(xlabel="iteration", ylabel="residual / load", title="Truss at 0.9 of the limit load", xlim=(-0.5, 25), ylim=(1e-16, 1e3)); a.legend(loc="upper right"); save(fig, "ch05_newton.pdf")


# ------------------------------------------------------------------------------------------ (M) shallow arch
ARCH = dict(l=100.0, t=1.0, b=10.0, E=70e3)                             # mm, MPa; Poisson's ratio zero


def arch_theory(ratio, n=6000):
    """Clamped parabolic arch, rise ``ratio`` thicknesses, central force: all equilibrium states of shallow-arch theory, one linear problem and one
    quadratic equation for every value of the thrust N = EI k^2.  Returns k l, load, deflection of the crown."""
    l, t, b, E = (ARCH[q] for q in "ltbE"); h, EI, EA = ratio * t, E * b * t ** 3 / 12, E * b * t; x = np.linspace(0, l / 2, 1501); up = 4 * h * (l - 2 * x) / l ** 2; out = []
    for k in np.linspace(0.02, 9.6, n) / l:
        c, s = np.cos(k * l / 2), np.sin(k * l / 2); A = np.array([[1, 0, 1, 0], [0, 1, 0, k], [0, 1, -k * s, k * c], [0, 0, k ** 3 * s, -k ** 3 * c]])
        q0, q1 = np.linalg.solve(A, [0, 0, 4 * h / l, 0]), np.linalg.solve(A, [0, 0, 0, -0.5 / EI])
        w = lambda q, p: q[0] + q[1] * x + q[2] * np.cos(k * x) + q[3] * np.sin(k * x) - p * 4 * h / l ** 2 * x ** 2; dw = lambda q, p: q[1] - k * q[2] * np.sin(k * x) + k * q[3] * np.cos(k * x) - p * 8 * h / l ** 2 * x
        d0, d1 = dw(q0, 1), dw(q1, 0); a2, a1, a0 = -np.trapezoid(d1 * d1, x), np.trapezoid(2 * (up - d0) * d1, x), np.trapezoid(2 * up * d0 - d0 * d0, x) - k * k * EI * l / EA; D = a1 * a1 - 4 * a2 * a0
        if D >= 0:
            out += [(k * l, P, w(q0, 1)[-1] + P * w(q1, 0)[-1]) for P in ((-a1 + np.sqrt(D)) / (2 * a2), (-a1 - np.sqrt(D)) / (2 * a2))]
    out = np.array(out); return out[np.argsort(out[:, 2])]


def arch_mesh(ratio, nx=40, nz=1):
    """Hex20 mesh, one element through the thickness.  Returns mesh, index of the nodes on the lattice."""
    l, t, b, h = ARCH["l"], ARCH["t"], ARCH["b"], ratio * ARCH["t"]; X, Y, Z = np.linspace(0, l, 2 * nx + 1), (-t / 2, 0.0, t / 2), np.linspace(0, b, 2 * nz + 1); idx, nodes = {}, []

    def node(i, j, k):
        if (i, j, k) not in idx:
            s = 4 * h * (l - 2 * X[i]) / l ** 2; c = 1 / np.hypot(1, s); idx[i, j, k] = len(nodes); nodes.append((X[i] - s * c * Y[j], 4 * h * X[i] * (l - X[i]) / l ** 2 + c * Y[j], Z[k]))
        return idx[i, j, k]
    C = np.array([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]); M = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]; loc = np.r_[C, [(C[p] + C[q]) // 2 for p, q in M]]
    el = [[node(2 * i + a, j, 2 * k + c) for a, j, c in loc.tolist()] for i in range(nx) for k in range(nz)]; return Mesh(nodes=np.array(nodes), elements=np.array(el), dim=3), idx


def arch_run(ratio, nx, steps, count=True):
    """Arc length on the solid arch; cached.  Load of the crown spread over upper and lower edge of its cross-section."""
    import time
    from fea_engine.material import Material
    name = CACHE / f"ch05_arch_{ratio:g}_{nx}.npz"
    if not name.exists():
        m, idx = arch_mesh(ratio, nx); f = FESystem(m, elmod.Hex20SolidTL()); f.batched = True; f.fix_dofs([v for (i, _, _), v in idx.items() if i in (0, 2 * nx)], [0, 1, 2]); crown = [v for (i, j, k), v in idx.items() if i == nx and j != 1 and k % 2 == 0]
        for v in crown:
            f.add_nodal_force([v], 1, -1.0 / len(crown))
        mat = Material(E=ARCH["E"], nu=0.0); t0 = time.perf_counter(); lam, U = nls.solve_nonlinear_arc_length(f, mat, delta_L=0.0275 * ratio * np.sqrt(len(m.nodes)), n_steps=steps, tol=1e-6, max_iter=30, sparse_tangent=True); t0 = time.perf_counter() - t0; fr = np.asarray(f.free_dofs)
        neg = [int((np.linalg.eigvalsh(np.asarray(f.assemble_tangent_stiffness(u, mat))[np.ix_(fr, fr)]) < 0).sum()) for u in U] if count else []
        np.savez(name, lam=lam, U=U, w=-U[:, 3 * np.array(crown) + 1].mean(axis=1), neg=neg, time=t0, n=len(fr))
    return dict(np.load(name))


def peak(w, P, sign=1):
    from scipy.interpolate import CubicSpline
    s = CubicSpline(w, P); r_ = [v for v in s.derivative().roots(extrapolate=False) if sign * s(v, 2) < 0]; return float(r_[0]), float(s(r_[0]))


def exp_arch():
    """Shallow clamped arch of solid elements against shallow-arch theory; thrust at which it can tip sideways."""
    from scipy.optimize import brentq
    kb = brentq(lambda q: np.tan(q / 2) - q / 2, 8.8, 9.2); num("cnlArchKb", f"{kb:.3f}"); lim = brentq(lambda r_: arch_theory(r_, 9000)[:, 0].max() - kb, 5.0, 6.0, xtol=2e-3); num("cnlArchRatio", f"{lim:.1f}")
    th = arch_theory(4.0); rows = []; first = th[(th[:, 2] < 2.6)]; Pt = first[:, 1].max(); wt = first[first[:, 1].argmax(), 2]; low = th[(th[:, 2] > 3) & (th[:, 2] < 6)]; Pl = low[:, 1].min()
    for nx in (10, 20, 40, 60):
        z = arch_run(4.0, nx, 36, nx == 40); w, P = peak(z["w"], z["lam"]); _, Q = peak(z["w"], z["lam"], -1); rows.append(["%d" % nx, "%d" % z["n"], f"{P:.2f}", f"{w:.2f}", f"{Q:.2f}", f"${100 * (P / Pt - 1):+.1f}$", f"{z['time']:.0f}"]); print("arch", nx, P, w, Q, Pt, wt, Pl, z["time"], z["neg"])
    rows.append(["theory", "1", f"{Pt:.2f}", f"{wt:.2f}", f"{Pl:.2f}", "", ""])
    with open(os.path.join(TAB, "ch05_arch.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n\\shortstack[l]{elements\\\\along the arch} & unknowns & \\shortstack[r]{limit\\\\load (N)} & \\shortstack[r]{crown\\\\there (mm)} & \\shortstack[r]{lowest load\\\\after it (N)} & \\shortstack[r]{difference of the\\\\limit load (\\%)} & \\shortstack[r]{time\\\\(s)} \\\\\n\\midrule\n" + "".join(" & ".join(q) + " \\\\\n" for q in rows) + "\\bottomrule\n\\end{tabular}\n")
    z = arch_run(4.0, 40, 36); h = arch_run(8.0, 40, 40); t8 = arch_theory(8.0); k0 = (th[(th[:, 2] > 0) & (th[:, 2] < 0.02)][-1]); lin = k0[1] / k0[2]
    num("cnlArchP", rows[2][2]); num("cnlArchPt", f"{Pt:.1f}"); num("cnlArchDiff", f"{abs(100 * (float(rows[3][2]) / Pt - 1)):.1f}"); num("cnlArchN", z["n"]); num("cnlArchNegA", int(z["neg"].max())); num("cnlArchNegB", int(h["neg"].max())); num("cnlArchLin", f"{100 * Pt / lin / wt:.0f}"); P8, W8 = peak(h["w"], h["lam"])[::-1]; T8 = t8[t8[:, 2] < 4.8][:, 1].max(); num("cnlArchEight", f"{P8:.1f}"); num("cnlArchEightDiff", f"{abs(100 * (P8 / T8 - 1)):.1f}"); num("cnlArchEl", 40)
    two = np.flatnonzero(h["neg"] == 2); num("cnlArchTwoA", f"{h['w'][two[0]] / 8:.2f}"); num("cnlArchTwoB", f"{h['w'][two[-1]] / 8:.2f}"); num("cnlArchTwoLim", f"{W8 / 8:.2f}"); tk = t8[np.flatnonzero(t8[:, 0] >= kb)]; num("cnlArchTwoTa", f"{tk[:, 2].min() / 8:.2f}"); num("cnlArchTwoTb", f"{tk[:, 2].max() / 8:.2f}"); print("two negative", h["w"][two[0]] / 8, h["w"][two[-1]] / 8, "theory", tk[:, 2].min() / 8, tk[:, 2].max() / 8, "P8", P8, T8)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained"); a = ax[0]; s = th[(th[:, 2] < 6.8)]; a.plot(s[:, 2], s[:, 1], color="k", lw=1.2, label="arch theory"); keep = z["w"] < 6.8; a.plot(z["w"][keep], z["lam"][keep], "o", mfc="none", color=BLUE, label="solid elements"); g = np.linspace(0, 0.9, 2); a.plot(g, lin * g, "--", color=GREY, label="linear analysis"); a.set(xlabel="deflection of the crown (mm)", ylabel="load (N)", title="Rise of 4 thicknesses", ylim=(0, 110)); a.legend(loc="upper center")
    a = ax[1]
    for r_, col in ((4.0, BLUE), (lim, GOLD), (8.0, RED)):
        q = arch_theory(r_); q = q[(q[:, 2] / r_ < 1.75)]; a.plot(q[:, 2] / r_, q[:, 0], color=col, label="rise %.1f thicknesses" % r_)
    a.axhline(kb, ls=":", color="k"); a.text(0.87, 10.0, "above the dotted line:\nsideways tipping", ha="center", va="center"); a.set(xlabel="deflection of the crown / rise", ylabel="thrust number $k\\ell$", title="Compression in the arch", ylim=(0, 11.2)); a.legend(loc="lower center"); save(fig, "ch05_arch.pdf")


def main():
    print(platform.platform(), "numpy", np.__version__, flush=True)
    parts = (fig_places, fig_truss_geometry, fig_newton, exp_objectivity, exp_tangent, exp_vonmises, fig_paths, fig_return, exp_plasticity, exp_drivers, exp_elastica, exp_shapes, tab_options, exp_hyper, exp_radius, exp_arch, exp_transient)
    for part in parts:
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            part()
    if len(sys.argv) > 1:
        print(NUM); return
    num("cnlMachine", f"{platform.system()} {platform.release()}, {os.cpu_count()} CPUs, NumPy {np.__version__}")
    with open(os.path.join(TAB, "numbers_ch05.tex"), "w") as fh:
        fh.write("% generated by scripts/ch05_assets.py -- do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n")
    print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
