# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch11_assets.py -- numbers, figures and tables of Chapter 15 (substructuring, file ch11 since version 3), version 4.

Wing, pylon and engine (ch11_wing.py): Craig-Bampton, Rubin and MacNeal in the assembly, interface shapes, estimates of the error, another engine; the
beam of version 3 cut in two, with a clamped and with a floating half.  Writes figures/ch11_*.pdf, tables/ch11_*_v4.tex and
tables/numbers_ch11_v4.tex (prefix ccw).  Opening figure and meshes: intro_pictures.py.  Run from the repository root (about 20 minutes and 4 GB the
first time, then cached; the reduced matrices, 400 MB, stay in the temporary folder):
    OMP_NUM_THREADS=4 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch11_assets.py [exp_wing ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / "scripts")]

import ch11_wing as cw
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine.cms import couple, craig_bampton, free_interface_cms, guyan, reduced_frequencies

NUM = {}
TMP = Path(tempfile.gettempdir())
KEEP = (60, 16, 16), (30, 16, 16)                                              # modes computed per part: Craig-Bampton, Rubin
NF = 10                                                                        # frequencies compared


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    if not x:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if m != "1" or d else f"$10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch11_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def kept(name, run):
    """Large intermediate results, in the temporary folder."""
    f = TMP / ("ch11_%s.pkl" % name)
    if not f.exists():
        f.write_bytes(pickle.dumps(run(), 4))
    return pickle.loads(f.read_bytes())


_A = {}


def wing():
    if not _A:
        _A["a"] = kept("wing", lambda: cw.Assembly(2))
    return _A["a"]


def reference(engine=1.0):
    def run():
        f, P, _, _, t = wing().full(16, engine); return f, P, t
    return kept("full_%g" % engine, run)


def part(p, how, mass=1.0):
    def run():
        t = time.perf_counter(); m = wing().reduce(p, KEEP[how != "cb"][p], how, mass); t = time.perf_counter() - t; m.T = m.T.astype(np.float32) if how == "cb" else np.zeros((0, 0)); return m, t
    return kept("%s_%d_%g" % (how, p, mass), run)


def fewer(m, n, method="rubin"):
    """Rubin's or MacNeal's model with the first n modes of a Rubin model with more: every other mode goes back into the flexibility."""
    nb = len(m.interface); N = m.n_modes; G = np.linalg.inv(m.K[:nb, :nb]); Pb = -G @ m.K[:nb, nb:]; Phi = np.vstack([Pb, np.eye(N)]); lam = m.omega_free ** 2; Gn = np.vstack([G, np.zeros((N, nb))]) + Phi[:, n:] / lam[n:] @ Pb[:, n:].T
    S = np.linalg.inv(Gn[:nb]); C = np.hstack([Gn @ S, Phi[:, :n] - Gn @ (S @ Pb[:, :n])]); K, M = C.T @ m.K @ C, C.T @ m.M @ C
    if method == "macneal":
        M = np.zeros_like(K); M[nb:, nb:] = np.eye(n)
    from dataclasses import replace
    return replace(m, K=0.5 * (K + K.T), M=0.5 * (M + M.T), n_modes=n, omega_free=m.omega_free[:n])


def run_wing():
    a = wing(); f, P, tf = reference(); C = [part(p, "cb") for p in range(3)]; R = [part(p, "rubin") for p in range(3)]; top = f[NF - 1]; hz = lambda m: m.solve_modal(NF)[0]; err = lambda m, ref=f: (hz(m) / ref[:NF] - 1).tolist()
    out = dict(n=a.n, nb=[len(q) for q in a.cut], sizes=[len(d) for d in a.dofs], f=f.tolist(), t_full=tf, t_cb=[c[1] for c in C], t_rubin=[r[1] for r in R], fixed=[(c[0].omega_fixed / 2 / np.pi).tolist() for c in C], free=[(r[0].omega_free / 2 / np.pi).tolist() for r in R], elements=np.bincount(a.part).tolist())
    cb = lambda n: a.join([cw.truncate(c[0], k) for c, k in zip(C, n)]); fr = lambda n, how="rubin": a.join([fewer(r[0], k, how) for r, k in zip(R, n)]); cut = lambda c, which: [int(max((np.array(q) < c * top).sum(), 6 if which == "free" and p else 0)) for p, q in enumerate(out[which])]
    out["guyan"] = err(cb((0, 0, 0))); out["cuts"] = {}
    for c in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        n, m = cut(c, "fixed"), cut(c, "free"); out["cuts"][str(c)] = dict(cb=n, cberr=err(cb(n)), fr=m, ruerr=err(fr(m)), mcerr=err(fr(m, "macneal"))); print(c, n, m, *(max(map(abs, out["cuts"][str(c)][k])) for k in ("cberr", "ruerr", "mcerr")), flush=True)
    out["same"] = {str(n): [err(cb(n)), err(fr(n)), err(fr(n, "macneal"))] for n in ((8, 6, 6), (12, 6, 6), (16, 8, 8), (20, 10, 10), (30, 16, 16))}
    for n in out["same"]:
        print(n, [max(map(abs, q)) for q in out["same"][n]], flush=True)
    # interface shapes
    n3, r3 = cut(3.0, "fixed"), cut(3.0, "free"); m, r = cb(n3), fr(r3); out["n3"], out["r3"] = n3, r3; g1, g2 = a.maps[0], a.maps[2]; out["shapes"] = {}
    for k in (4, 6, 8, 10, 12, 16, 20, 30, 40, 60):
        S = np.zeros((a.nb, 2 * (k // 2)))
        for q, (g, h) in enumerate(((g1, slice(0, k // 2)), (g2, slice(k // 2, None)))):
            S[g, h] = la.eigh(m.K[np.ix_(g, g)], m.M[np.ix_(g, g)])[1][:, :k // 2]
        out["shapes"][k] = [err(m.reduce_interface(k)), err(r.reduce_interface(k)), err(m.reduce_interface(shapes=S))]; print(k, [max(map(abs, q)) for q in out["shapes"][k]], flush=True)
    rig = a.rigid(); rig /= np.linalg.norm(rig, axis=0); out["rigid"] = err(m.reduce_interface(shapes=rig)); print("rigid", max(map(abs, out["rigid"])))
    # rigid motions and the lowest shapes of each interface found with the parts apart
    small = m.reduce_interface(12); w, X = small.solve_modal(NF); t = time.perf_counter(); small.solve_modal(NF); out["t_small"] = time.perf_counter() - t; out["small_n"] = small.n
    # estimate 1: modes left out, from the full list of fixed-interface modes; estimate 2: residual in the energy norm
    n = cut(1.5, "fixed"); q = cb(n); w, X = q.solve_modal(NF); om2 = (2 * np.pi * w) ** 2; est = np.zeros(NF); out["n15"], out["true15"] = n, (w / f[:NF] - 1).tolist()
    for p, c in enumerate(C):
        mb = c[0].M[c[0].n_interface + n[p]:, :c[0].n_interface]; lam = c[0].omega_fixed[n[p]:] ** 2; s = mb @ X[:a.nb][a.maps[p]]; est += 0.5 * np.sum(s ** 2 * om2 / (lam[:, None] - om2), axis=0)
    out["est_modes"] = est.tolist(); f_, P_, Kf, Mf, _ = a.full(1); from rom_engine.frequency import sparse_factor; lu = sparse_factor(Kf); out["est_res"] = []
    for j in range(NF):
        u = np.zeros(3 * len(a.X))
        for p, c in enumerate(C):
            y = np.r_[X[a.maps[p], j], X[q.offsets[p]:q.offsets[p] + n[p], j]]; u[a.dofs[p]] = c[0].T[:, :len(y)] @ y
        u = u[a.free]; s = Kf @ u - om2[j] * (Mf @ u); out["est_res"].append(float(0.5 * (s @ lu.solve(s)) / (u @ (Kf @ u))))
    print("true", out["true15"], "\nmodes", out["est_modes"], "\nres", out["est_res"])
    return out


def run_engines():
    """Engines of other mass: only the engine is reduced again."""
    a = wing(); C = [part(p, "cb")[0] for p in range(2)]; w3 = json.loads((CACHE / "ch11_wing.json").read_text())["n3"]; out = dict(mass=[], f=[], full={}); W = [cw.truncate(C[p], w3[p]) for p in range(2)]
    for s in np.linspace(0.4, 2.0, 9):
        e, t = part(2, "cb", s) if s != 1.0 else part(2, "cb"); m = a.join([*W, cw.truncate(e, w3[2])]).reduce_interface(12); out["mass"].append(float(s)); out["f"].append(m.solve_modal(NF)[0].tolist()); out["t"] = t; print(s, t, flush=True)
    for s in (0.4, 2.0):
        out["full"][str(s)] = reference(s)[0].tolist()
    return out


def halves(floating):
    """The steel beam of version 3 (40 elements), cut in the middle; second half clamped at its end or floating."""
    from fea_engine import elements
    from fea_engine.geometry import generate_mesh
    from fea_engine.material import EI_beam, Material, Section
    from fea_engine.solver import FESystem

    def beam(L, n, fixed):
        s = FESystem(generate_mesh(dim=1, L=L, n=n), elements.Beam2DEulerBernoulli()); s.assemble_stiffness(EI_beam(Material(E=210e9, nu=0.3, rho=7800.0), Section(A=0.01, I=8.33e-6))); s.assemble_mass(78.0); d = np.setdiff1d(np.arange(2 * n + 2), [2 * q + r for q in fixed for r in (0, 1)]); return np.array(s.K)[np.ix_(d, d)], np.array(s.M)[np.ix_(d, d)]
    K, M = beam(1.0, 40, [0] if floating else [0, 40]); A, B = beam(0.5, 20, [0]), beam(0.5, 20, [] if floating else [20]); n = len(A[0]); return (K, M), (*A, [n - 2, n - 1]), (*B, [0, 1])


def run_beam():
    out = {}
    for name, fl in (("clamped", False), ("floating", True)):
        (K, M), a, b = halves(fl); ref = reduced_frequencies(K, M, 4)[0] / 2 / np.pi; rows = {}
        for n in (2, 3, 4, 5, 6, 8, 10):
            make = dict(cb=lambda *p: craig_bampton(*p, n), rubin=lambda *p: free_interface_cms(*p, n, "rubin", "interface"), macneal=lambda *p: free_interface_cms(*p, n, "macneal")); rows[n] = {k: float(np.max(np.abs(couple([g(*a), g(*b)], [[0, 1], [0, 1]]).solve_modal(4)[0] / ref - 1))) for k, g in make.items()}
        out[name] = rows; out[name + "_f"] = ref.tolist(); m = couple([craig_bampton(*a), craig_bampton(*b)], [[0, 1], [0, 1]]); out[name + "_all"] = float(np.max(np.abs(m.solve_modal(4)[0] / ref - 1)))
    (K, M), a, b = halves(False); v = np.arange(0, len(K), 2); g = guyan(K, M, v[np.round(np.linspace(0, len(v) - 1, 14)[1:-1]).astype(int)]); ref = reduced_frequencies(K, M, 4)[0]; out["guyan12"] = float(np.max(np.abs(reduced_frequencies(g.K, g.M, 4)[0] / ref - 1))); out["n"] = len(K)
    return out


def main():
    todo = sys.argv[1:] or ["exp_beam", "exp_wing", "sketches", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch11_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
