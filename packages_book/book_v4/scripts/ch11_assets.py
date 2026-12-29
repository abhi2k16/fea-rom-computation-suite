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


def pick(C, sel):
    """Assembly of Craig-Bampton models with the listed modes of each part."""
    from dataclasses import replace
    out = []
    for c, q in zip(C, sel):
        q = np.array(q, int); k = np.r_[np.arange(c.n_interface), c.n_interface + q]; out.append(replace(c, T=c.T[:, k], K=c.K[np.ix_(k, k)], M=c.M[np.ix_(k, k)], omega_fixed=c.omega_fixed[q], n_modes=len(q)))
    return wing().join(out)


def run_more():
    """Interface shapes of the Craig-Bampton assembly used for Rubin's models; modes chosen by their estimated effect; engines, frequency by frequency."""
    a = wing(); f = reference()[0]; C = [part(p, "cb")[0] for p in range(3)]; R = [part(p, "rubin")[0] for p in range(3)]; w = json.loads((CACHE / "ch11_wing.json").read_text()); g = a.nb; err = lambda m, ref=f: float(np.max(np.abs(m.solve_modal(NF)[0] / ref[:NF] - 1))); out = dict(rubin_shapes={}, chosen={}, engine={})
    m = a.join([cw.truncate(c, k) for c, k in zip(C, w["n3"])]); r = a.join([fewer(q, k) for q, k in zip(R, w["r3"])]); S = reduced_frequencies(m.K[:g, :g], m.M[:g, :g], 60)[1]; out["r_size"] = r.n - g
    for k in (6, 8, 10, 12, 16, 20, 30, 40, 60):
        out["rubin_shapes"][k] = err(r.reduce_interface(shapes=S[:, :k]))
    base = a.join([cw.truncate(c, k) for c, k in zip(C, (10, 0, 0))]); q, X = base.solve_modal(NF); om2 = (2 * np.pi * q) ** 2; score = []
    for p, c in enumerate(C):
        P = (c.M[c.n_interface:, :c.n_interface] @ X[:g][a.maps[p]]) ** 2; lam = c.omega_fixed[:, None] ** 2; score += [(float(np.max(P[l] * om2 / abs(lam[l] - om2))), p, l) for l in range(c.n_modes)]
    score.sort(reverse=True); freq = sorted((v, p, l) for p, c in enumerate(C) for l, v in enumerate(c.omega_fixed))
    for n in (10, 14, 20, 30, 40):
        pair = [[[l for _, t, l in q[:n] if t == p] for p in range(3)] for q in (score, freq)]; out["chosen"][n] = [[len(q) for q in pair[0]], err(pick(C, pair[0])), [len(q) for q in pair[1]], err(pick(C, pair[1]))]
    for s in (0.4, 2.0):
        ref = reference(s)[0]; e = part(2, "cb", s)[0]
        for k, n in ((12, 2), (20, 2), (12, 8), (20, 8)):
            z = a.join([*[cw.truncate(C[p], w["n3"][p]) for p in range(2)], cw.truncate(e, n)]).reduce_interface(k); out["engine"]["%g_%d_%d" % (s, k, n)] = (z.solve_modal(NF)[0] / ref[:NF] - 1).tolist()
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


def run_cause():
    """Shapes found for each interface alone, with and without the six rigid motions of the pylon that move both of its ends."""
    a = wing(); f = reference()[0]; n = json.loads((CACHE / "ch11_wing.json").read_text())["n3"]; m = a.join([cw.truncate(part(p, "cb")[0], k) for p, k in enumerate(n)]); S = np.zeros((a.nb, 12))
    for q, g in enumerate((a.maps[0], a.maps[2])):
        S[g, 6 * q:6 * q + 6] = la.eigh(m.K[np.ix_(g, g)], m.M[np.ix_(g, g)])[1][:, :6]
    x = a.X[a.gamma // 3] - a.X[a.gamma // 3].mean(axis=0); R = np.zeros((a.nb, 6)); d = a.gamma % 3
    for k in range(3):
        e = np.eye(3)[k]; R[:, k] = d == k; R[:, 3 + k] = np.cross(e, x)[np.arange(a.nb), d]
    err = lambda S: float(np.max(np.abs(m.reduce_interface(shapes=S).solve_modal(NF)[0] / f[:NF] - 1))); u = lambda A: np.linalg.qr(A)[0]; return dict(alone=err(u(S)), together=err(u(np.c_[R, S])), only=err(u(R)))


def run_shape():
    """The ten modes of the full model against the modes of the same shape in the reduced ones.  The tenth and the eleventh frequency lie 3 Hz apart
    and change places when few modes are kept.  Shapes are compared by the displacements of the interfaces, which every model contains, and for
    the Craig-Bampton models also by all displacements, weighted with the mass."""
    a = wing(); f, P, K, M, _ = a.full(16); at = np.searchsorted(a.free, a.gamma); Pb = P[at] / np.linalg.norm(P[at], axis=0); C = [part(p, "cb")[0] for p in range(3)]; R = [part(p, "rubin")[0] for p in range(3)]; w = json.loads((CACHE / "ch11_wing.json").read_text()); out = dict(f=f.tolist(), rows={})

    def match(q, whole=False):
        v, X = q.solve_modal(20); B = X[:a.nb] / np.linalg.norm(X[:a.nb], axis=0); mac = (Pb.T @ B) ** 2
        if whole:
            U = np.zeros((a.n, 20))
            for j in range(20):
                u = np.zeros(3 * len(a.X))
                for p in range(3):
                    u[a.dofs[p]] = q.expand(p, X[:, j])
                U[:, j] = u[a.free]
            mac = (P.T @ (M @ U)) ** 2 / np.einsum("ij,ij->j", U, M @ U)
        k = mac[:NF].argmax(axis=1); return dict(error=(v[k] / f[:NF] - 1).tolist(), place=(k + 1).tolist(), mac=mac[np.arange(NF), k].tolist(), order=(v[:NF] / f[:NF] - 1).tolist(), f=v[:12].tolist(), tenth=int(mac[:, 9].argmax()) + 1)
    cb = lambda n: a.join([cw.truncate(c, k) for c, k in zip(C, n)]); fr = lambda n, how="rubin": a.join([fewer(r, k, how) for r, k in zip(R, n)])
    for c in ("1.0", "1.5", "2.0", "3.0", "4.0", "6.0"):
        out["rows"]["cut " + c] = match(cb(w["cuts"][c]["cb"]), True)
    for n in ((20, 0, 3), (24, 0, 2), (15, 0, 5), (19, 0, 1), (20, 0, 5)):
        out["rows"]["cb %d %d %d" % n] = match(cb(n), True)
    out["rows"]["cut 1.5 interface only"] = match(cb(w["cuts"]["1.5"]["cb"]))
    for n in ((8, 6, 6), (12, 6, 6), (16, 8, 8), (20, 10, 10), (30, 16, 16)):
        out["rows"]["same cb %d %d %d" % n] = match(cb(n), True); out["rows"]["same cb %d %d %d interface only" % n] = match(cb(n))
        for how in ("rubin", "macneal"):
            out["rows"]["same %s %d %d %d" % (how, *n)] = match(fr(n, how))
    for n in ((8, 12, 12), (9, 6, 6), (10, 6, 6), (12, 6, 6)):
        out["rows"]["rubin %d %d %d" % n] = match(fr(n))
    return out


def run_beam():
    out = {}
    for name, fl in (("clamped", False), ("floating", True)):
        (K, M), a, b = halves(fl); ref = reduced_frequencies(K, M, 4)[0] / 2 / np.pi; rows = {}
        for n in (2, 3, 4, 5, 6, 8, 10):
            make = dict(cb=lambda *p: craig_bampton(*p, n), rubin=lambda *p: free_interface_cms(*p, n, "rubin", "interface"), macneal=lambda *p: free_interface_cms(*p, n, "macneal")); rows[n] = {k: float(np.max(np.abs(couple([g(*a), g(*b)], [[0, 1], [0, 1]]).solve_modal(4)[0] / ref - 1))) for k, g in make.items()}
        out[name] = rows; out[name + "_f"] = ref.tolist(); m = couple([craig_bampton(*a), craig_bampton(*b)], [[0, 1], [0, 1]]); out[name + "_all"] = float(np.max(np.abs(m.solve_modal(4)[0] / ref - 1)))
    (K, M), a, b = halves(False); v = np.arange(0, len(K), 2); g = guyan(K, M, v[np.round(np.linspace(0, len(v) - 1, 14)[1:-1]).astype(int)]); ref = reduced_frequencies(K, M, 4)[0]; out["guyan12"] = float(np.max(np.abs(reduced_frequencies(g.K, g.M, 4)[0] / ref - 1))); out["n"] = len(K)
    return out


def exp_beam():
    b = stored("beam", run_beam); num("ccwBn", b["n"]); num("ccwBall", sci(max(b["clamped_all"], b["floating_all"]))); num("ccwBguy", sci(b["guyan12"], 1))
    for t, k in (("C", "clamped"), ("F", "floating")):
        for m, u in (("Cb", "cb"), ("Ru", "rubin"), ("Mc", "macneal")):
            num("ccwB%s%s" % (t, m), sci(b[k]["5"][u], 1)); num("ccwB%s%sTwo" % (t, m), sci(b[k]["2"][u]) if b[k]["2"][u] < 0.05 else "%.0f\\,\\%%" % (100 * b[k]["2"][u]))
    q = b["clamped"]; rate = lambda u: np.log(q["10"][u] / q["5"][u]) / np.log(2); num("ccwRateCb", "%.0f" % -rate("cb")); num("ccwRateMc", "%.0f" % -rate("macneal")); num("ccwRateRu", "%.0f" % -rate("rubin")); return b


def exp_wing():
    w = stored("wing", run_wing); e = stored("engines", run_engines); m = stored("more", run_more); big = lambda v: float(np.max(np.abs(v))); pct = lambda v: "%.0f\\,\\%%" % (100 * v) if v >= 0.1 else "%.1f\\,\\%%" % (100 * v)
    f = w["f"]; nb = sum(w["nb"]); offl = sum(w["t_cb"])
    for k, v in dict(N=count(w["n"]), Nwing=count(w["sizes"][0]), Npylon=count(w["sizes"][1]), Nengine=count(w["sizes"][2]), Ga=w["nb"][0], Gb=w["nb"][1], G=nb, El=count(sum(w["elements"])), Fone="%.0f" % f[0], Ften="%.0f" % f[9], Tfull="%.0f" % w["t_full"], Tcb="%.0f" % offl, TcbW="%.0f" % w["t_cb"][0], TcbE="%.0f" % w["t_cb"][2], TruW="%.0f" % w["t_rubin"][0], Tsmall="%.1f" % (1e3 * w["t_small"]), Small=w["small_n"], FixW="%.0f" % w["fixed"][0][0], FixP=count(round(w["fixed"][1][0], -2)), FixE=count(round(w["fixed"][2][0], -1)), Gone=pct(w["guyan"][0]), Gmax=pct(big(w["guyan"])), Rig=pct(big(w["rigid"])), Rsize=m["r_size"]).items():
        num("ccw" + k, v)
    num("ccwNthree", "%d, %d and %d" % tuple(w["n3"])); num("ccwRthree", "%d, %d and %d" % tuple(w["r3"])); num("ccwSumThree", sum(w["n3"])); num("ccwCthree", sci(big(w["cuts"]["3.0"]["cberr"]))); num("ccwRuThree", sci(big(w["cuts"]["3.0"]["ruerr"]))); num("ccwRuOneFive", sci(big(w["cuts"]["1.5"]["ruerr"]))); num("ccwCOneFive", sci(big(w["cuts"]["1.5"]["cberr"])))
    s = w["shapes"]; num("ccwSten", sci(big(s["10"][0]))); num("ccwStwelve", sci(big(s["12"][0]))); num("ccwSsix", sci(big(s["6"][0]))); num("ccwSalone", pct(big(s["12"][2]))); num("ccwSaloneMax", pct(big(s["60"][2]))); num("ccwSown", pct(big(s["12"][1]))); num("ccwRuS", sci(m["rubin_shapes"]["12"])); num("ccwRuSthirty", sci(m["rubin_shapes"]["30"])); num("ccwRuSn", 12 + m["r_size"])
    sh = stored("shape", run_shape)["rows"]; top = lambda k: big(sh[k]["error"]); rows = [["interfaces only (Guyan)", "0", "%d" % nb, "%.2f" % big(w["guyan"]), "--"]]
    for c in ("1.0", "1.5", "2.0", "3.0", "4.0", "6.0"):
        q = w["cuts"][c]; rows.append(["Craig--Bampton, modes up to $%g\\,f_{10}$" % float(c), " + ".join(map(str, q["cb"])), "%d" % (nb + sum(q["cb"])), sci(big(q["cberr"]), 1), sci(top("cut " + c), 1)])
    table("ch11_cutoff_v4.tex", "@{}llrrr@{}", r"Reduced model & \shortstack[l]{modes of wing\\+ pylon + engine} & unknowns & \shortstack[r]{largest error,\\by number} & \shortstack[r]{largest error,\\by shape}", rows)
    rows = []
    for k in ("(8, 6, 6)", "(12, 6, 6)", "(16, 8, 8)", "(20, 10, 10)", "(30, 16, 16)"):
        n = [int(v) for v in re.findall(r"\d+", k)]; q = [big(v) for v in w["same"][k]]; rows.append([" + ".join(map(str, n)), "%d" % (nb + sum(n))] + [sci(v, 1) for v in q])
    table("ch11_methods_v4.tex", "@{}lrrrrr@{}", r"\shortstack[l]{Modes of wing\\+ pylon + engine} & unknowns & \shortstack[r]{Craig--Bampton,\\by number} & \shortstack[r]{Craig--Bampton,\\by shape} & MacNeal & Rubin", [r[:3] + [sci(top("same cb " + r[0].replace(" + ", " ")), 1), r[4], r[3]] for r in rows]); a, b = w["same"]["(30, 16, 16)"][:2]; num("ccwGain", "%.0f" % (big(a) / big(b)))
    rows = [["%d" % (j + 1), "%.0f" % f[j], sci(w["true15"][j], 1), sci(w["est_modes"][j], 1), sci(w["est_res"][j], 1)] for j in range(NF)]; swap = sh["cut 1.5"]["f"][9] / f[10] - 1; rows[9][0] += ", by number"; rows.append(["10, by shape", "%.0f" % f[10], sci(swap, 1), rows[9][3], rows[9][4]]); table("ch11_estimate_v4.tex", "@{}rrrrr@{}", r"mode & frequency (Hz) & true error & \shortstack[r]{from the modes\\left out} & \shortstack[r]{from the\\residual}", rows)
    t = np.array(w["true15"]); r = np.array(w["est_modes"]) / t; r2 = np.array(w["est_res"]) / t; num("ccwEstLo", "%.2f" % r[:9].min()); num("ccwEstHi", "%.2f" % r[:9].max()); num("ccwEstTen", "%.2f" % r[9]); num("ccwResLo", "%.2f" % r2[:9].min()); num("ccwResHi", "%.2f" % r2[:9].max()); num("ccwResTen", "%.2f" % r2[9]); num("ccwEstEl", "%.2f" % (w["est_modes"][9] / swap)); num("ccwResEl", "%.2f" % (w["est_res"][9] / swap))
    num("ccwFel", "%.0f" % f[10]); num("ccwSwOne", "%.0f" % sh["cut 1.5"]["f"][9]); num("ccwSwTwo", "%.0f" % sh["cut 1.5"]["f"][10]); num("ccwEngThird", count(round(w["fixed"][2][2], -1))); num("ccwFreeNine", "%.0f" % w["free"][0][8]); num("ccwFreeTen", count(round(w["free"][0][9], -1)))
    for k, r in (("COneFiveS", "cut 1.5"), ("CthreeS", "cut 3.0"), ("ThirdOn", "cb 20 0 3"), ("ThirdOff", "cb 24 0 2"), ("PickS", "cb 15 0 5"), ("PickFrS", "cb 19 0 1"), ("CfewS", "same cb 8 6 6"), ("RfewS", "same rubin 8 6 6"), ("RnineS", "rubin 8 12 12")):
        num("ccw" + k, pct(top(r)) if top(r) >= 0.01 else sci(top(r)))
    q = m["chosen"]["20"]; num("ccwPickN", "%d, %d and %d" % tuple(q[0])); num("ccwPick", sci(q[1])); num("ccwPickFr", sci(q[3])); q = m["chosen"]["10"]; num("ccwPickTen", sci(q[1])); num("ccwPickTenFr", sci(q[3]))
    for k, v in m["engine"].items():
        print(k, np.array(v).round(5))
    F = np.array(e["f"]); num("ccwTe", "%.0f" % e["t"]); num("ccwFthreeLo", "%.0f" % F[0, 2]); num("ccwFthreeHi", "%.0f" % F[-1, 2]); num("ccwEngLight", sci(big(m["engine"]["0.4_12_2"]))); v = m["engine"]["2_12_2"]; num("ccwEngHeavy", sci(big(v[:9]))); num("ccwEngHeavyTen", pct(big(v))); num("ccwEngMore", sci(big(m["engine"]["2_20_8"]))); print({k: v for k, v in NUM.items()})
    q = stored("cause", run_cause); print(q); num("ccwCause", pct(q["together"])); num("ccwCauseSix", pct(q["only"]))
    # figures
    beam = stored("beam", run_beam)["floating"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained"); tot = [sum(int(v) for v in re.findall(r"\d+", k)) for k in w["same"]]
    for i, (lab, c, mk) in enumerate((("Craig-Bampton", BLUE, "o"), ("Rubin", RED, "s"), ("MacNeal", GOLD, "^"))):
        ax[0].semilogy(tot, [big(q[i]) for q in w["same"].values()], mk + "-", color=c, label=lab); ax[1].semilogy([int(k) for k in beam], [q[("cb", "rubin", "macneal")[i]] for q in beam.values()], mk + "-", color=c)
    ax[0].set(xlabel="modes of all parts together", ylabel="largest error of the frequencies", title="Wing, pylon and engine", ylim=(1e-6, 0.3)); ax[0].legend(loc="lower left"); ax[1].set(xlabel="modes per half", title="Beam cut in two, one half floating"); save(fig, "ch11_methods.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained"); k = [int(v) for v in s]; a = ax[0]; a.semilogy(k, [big(q[2]) for q in s.values()], "^-", color=GOLD, label="each interface alone"); a.semilogy(k, [big(q[0]) for q in s.values()], "o-", color=BLUE, label="whole assembly, Craig-Bampton"); q = m["rubin_shapes"]; a.semilogy([int(v) for v in q], list(q.values()), "s-", color=RED, label="whole assembly, Rubin"); a.semilogy([12], [big(w["rigid"])], "D", color=GREY, ms=8, label="rigid interfaces"); a.set(xlabel="interface shapes", ylabel="largest error of the frequencies", ylim=(1e-10, 20), title="Shapes instead of %d unknowns" % nb); a.legend(loc="lower left", fontsize=11)
    a = ax[1]; x = e["mass"]; cols = (GREY, BLUE, RED, GOLD, "#6a51a3"); [a.plot(x, F[:, j], "-", color=c, lw=2) for j, c in enumerate(cols)]; [a.plot([0.4, 1.0, 2.0], [e["full"]["0.4"][j], f[j], e["full"]["2.0"][j]], "o", color=c, ms=7) for j, c in enumerate(cols)]; a.plot([], [], "o", color="k", label="full model"); a.plot([], [], "-", color="k", label="engine reduced again"); a.set(xlabel="mass of the engine / design value", ylabel="frequency (Hz)", title="Nine engines, one wing", ylim=(0, 390)); a.legend(loc="upper right", fontsize=11); save(fig, "ch11_interface.pdf")


def sketches():
    """The hand example; what is left of a mode that is dropped."""
    fig, a = plt.subplots(figsize=(8.6, 2.6), layout="constrained"); a.axis("off"); a.set(xlim=(-0.5, 12.5), ylim=(-0.75, 2.45), aspect="equal")

    def spring(x0, x1, y=0.65, n=5):
        t = np.linspace(x0 + 0.2, x1 - 0.2, 2 * n + 1); a.plot(np.r_[x0, t, x1], y + 0.2 * np.r_[0, 0, [(-1) ** k for k in range(2 * n - 1)], 0, 0], color=pal.INK, lw=1.7)
    a.add_patch(plt.Rectangle((-0.3, -0.2), 0.3, 1.7, fc=pal.STEEL, ec=pal.INK)); a.add_patch(plt.Rectangle((12.0, -0.2), 0.3, 1.7, fc=pal.STEEL, ec=pal.INK)); spring(0, 2.4); spring(3.4, 5.85); spring(6.15, 8.6); spring(9.6, 12.0)
    for x, t, c in ((2.4, "a", pal.UPPER), (8.6, "c", pal.LOWER)):
        a.add_patch(plt.Rectangle((x, 0.15), 1.0, 1.0, fc=c, ec=pal.INK)); a.text(x + 0.5, 0.65, t, ha="center", va="center", fontsize=14)
    a.plot([6.0], [0.65], "o", color=pal.RED, ms=13, mec=pal.INK); a.plot([6.0, 6.0], [-0.45, 2.0], "--", color=pal.RED, lw=1.4); a.text(6.0, 2.15, "interface b", ha="center", color=pal.RED, fontsize=12.5); a.text(2.9, 1.75, "part A", ha="center", fontsize=13); a.text(9.1, 1.75, "part B", ha="center", fontsize=13); a.text(2.9, -0.35, "mass $m$", ha="center", fontsize=12); a.text(9.1, -0.35, "mass $m$", ha="center", fontsize=12); a.text(1.2, 1.1, "$k$", ha="center", fontsize=13); a.text(4.6, 1.1, "$k$", ha="center", fontsize=13); a.text(7.4, 1.1, "$k$", ha="center", fontsize=13); a.text(10.8, 1.1, "$k$", ha="center", fontsize=13); save(fig, "ch11_two.pdf")
    x = np.linspace(0, 0.93, 200); fig, a = plt.subplots(figsize=(6.4, 3.7), layout="constrained"); a.plot(x, 1 / (1 - x ** 2), color="k", lw=3, alpha=0.35, label="true answer of the mode"); a.plot(x, 1 + x ** 2, color=RED, lw=2, label="Rubin: $1+(\\omega/\\omega_\\ell)^2$"); a.plot(x, 0 * x + 1, color=GOLD, lw=2, label="MacNeal: $1$"); a.plot(x, 0 * x, color=GREY, lw=2, label="mode simply dropped: $0$"); a.set(xlabel=r"$\omega/\omega_\ell$", ylabel="flexibility at the interface", ylim=(-0.15, 3.6), xlim=(0, 1)); a.legend(loc="upper left"); save(fig, "ch11_dropped.pdf")


def listing():
    tex = BOOK / "chapters" / "ch11.tex"
    if not tex.exists():
        return
    body = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:cm-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S).group(1); r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch11_try_output.txt").write_text(r.stdout); print(r.stdout)


def main():
    todo = sys.argv[1:] or ["exp_beam", "exp_wing", "sketches", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch11_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
