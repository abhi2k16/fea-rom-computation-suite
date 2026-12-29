# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch16_pictures.py -- six pictures of the reproduction studies, drawn again with larger text (Chapter 22).

    python ch16_pictures.py [part ...]          parts: maps response greedy errmaps reference responses hyper   (default: all)

Reads the saved results of the study folders next to the repository (../../../../ROM_formulations).  Three things are needed that the
studies did not save, and they are computed here once and kept in cache/:

    maps       the error over the parameter plane of the rope problem.  The two reduced models are built again from the snapshots the
               study had chosen (no search is repeated), with the classes of the study's own script.  Mean and largest error are
               compared with the values stored in the study.
    response   the output of the trained neural operator for four loads.  The stored weights are read and evaluated with NumPy, without
               PyTorch.  The errors are compared with those stored in the study.

The other parts only draw.  Text is at least 7.5 pt in print.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import csv
import importlib.util
import json
import logging
import pickle
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BOOK = Path(__file__).resolve().parents[1]; FIG = BOOK / "figures"; CACHE = BOOK / "cache"
STUDY = BOOK.parents[2] / "ROM_formulations"
ROPE = STUDY / "contact-hybrid-rom" / "repro"; FRI = STUDY / "FE_ROM_Neural_Op" / "frino_repro"; PINN = STUDY / "FD-PINN_dynamics"
BLUE, ORANGE, GREEN, GREY = "#1f5fa8", "#d1601f", "#1a8f63", "#777777"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
W = 6.2                                                                             # printed width of the text in inches
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.7, "lines.linewidth": 1.3, "axes.grid": True, "grid.alpha": 0.3,
                     "grid.linewidth": 0.5, "pdf.fonttype": 42, "legend.frameon": False, "axes.titlepad": 4, "axes.labelpad": 2})


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=0.02, dpi=250); plt.close(fig); print("wrote", name)


# ----------------------------------------------------------------------------------------------------- data that must be computed
def maps():
    spec = importlib.util.spec_from_file_location("rope", ROPE / "rope_paper_repro.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rope = m.Rope(100); fom = m.FomCache(rope); g = m.grid(100, 120)

    def errors(hr):
        E, bad = m.fine_grid_errors(rope, hr, g, fom); return np.array([E[k] for k in ("u2", "lam2", "rec2")]) * 100, bad

    snaps = m.grid(10, 12); kw = dict(eps_u=1e-7, eps_dual=1e-1); hr, _, _ = m.make_hr(rope, snaps, fom, contact_margin=1, **kw); E, bad = errors(hr)
    mu = (0.07, 0.17); e, _ = m.hr_errors(rope, hr, mu, fom(mu)); one = [100 * e[k] for k in ("u2", "lam2", "rec2")]
    print("regular grid, contacts limited: mean", E.mean(1), "median", np.median(E, 1), "max", E.max(1), "failures", bad, "unknowns", hr.n_unknowns, "at", mu, one)
    # The study let every node of the reduced domain come into contact.  Its reduced matrix is then singular: rounding decides the result.
    rng = np.random.default_rng(0); coarse = m.grid(25, 30); P = {}
    for margin in (None, 1):
        rows = []
        for i in range(20):
            c = {}

            def shaken(mu):                                                         # snapshots changed in the last digit
                if tuple(mu) not in c: u, l = fom(mu); c[tuple(mu)] = (u * (1 + 1e-15 * rng.standard_normal(len(u))), l)
                return c[tuple(mu)]
            q, _, _ = m.make_hr(rope, snaps, shaken, contact_margin=margin, **kw); h = q.hy; A = h.V_P.T @ ((mu[0] * q.KaPE + 0.15 * q.KbPE) @ h.V_ext)
            F, _ = m.fine_grid_errors(rope, q, coarse, fom); rows.append([np.linalg.cond(A)] + [100 * np.mean(F[k]) for k in ("u2", "lam2", "rec2")])
        P[str(margin)] = np.array(rows); print("contacts limited" if margin else "all contacts", "cond, mean errors: min", P[str(margin)].min(0), "median", np.median(P[str(margin)], 0), "max", P[str(margin)].max(0))
    a, b = P["None"], P["1"]; ten = lambda x: "$10^{%d}$" % round(np.log10(x)); f = lambda x: "%.2f" % x; g1 = lambda x: "%.0f" % x if x >= 10 else "%.1f" % x
    num = dict(Uk=hr.n_unknowns, U=f(E[0].mean()), L=g1(E[1].mean()), R=g1(E[2].mean()), Umed=f(np.median(E[0])), Lmed=g1(np.median(E[1])), Rmed=g1(np.median(E[2])), Umax=g1(E[0].max()), Lmax=g1(E[1].max()), Rmax=g1(E[2].max()),
               Uone=f(one[0]), Lone=g1(one[1]), Rone=g1(one[2]), CondA=ten(np.median(a[:, 0])), CondB="$%.0f\\times10^{4}$" % (np.median(b[:, 0]) / 1e4), Alo=f(a[:, 1].min()), Ahi=g1(a[:, 1].max()), Llo=g1(a[:, 2].min()), Lhi=g1(a[:, 2].max()), Spread="%.0e" % np.ptp(b[:, 1]))
    (BOOK / "tables" / "numbers_ch16_rope.tex").write_text("% generated by scripts/ch16_pictures.py -- do not edit\n" + "".join("\\newcommand{\\crr%s}{%s\\xspace}\n" % kv for kv in num.items()), encoding="utf-8"); print(num)
    d = json.load(open(ROPE / "results" / "rope_results_L3e10.json")); sel = [tuple(s) for s in d["greedy_eta"]["selected"]]; prev = None
    for n in range(1, len(sel) + 1):                                                # the reduced domain may only grow: repeat the steps, without the search
        U = np.array([fom(s)[0] for s in sel[:n]]).T; L = np.array([fom(s)[1] for s in sel[:n]]).T
        hr = m.HRModel(rope, sel[:n], U, L, eps_u=1e-10, eps_dual=5e-2, layers=3, prev_elems=prev, contact_margin=1); prev = hr.elems
    G, bad = errors(hr); print("greedy: nodes", len(hr.P), "stored", d["greedy_eta"]["rid_nodes"][-1], "mean", G.mean(1), "max", G.max(1), "failures", bad)
    print("stored (50 x 60 points):", d["fig12"])
    np.savez_compressed(CACHE / "ch16_maps.npz", grid=np.array(g), regular=E, greedy=G, snaps=np.array(snaps), selected=np.array(sel))


def weights(path):
    """Arrays of a file written by torch.save, read without PyTorch."""
    z = zipfile.ZipFile(path); root = z.namelist()[0].split("/")[0]; T = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}

    def tensor(st, off, size, stride, *rest):
        if not size: return st[off]
        return np.lib.stride_tricks.as_strided(st[off:], size, [s * st.itemsize for s in stride]).copy()

    class Up(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2": return tensor
            if name.endswith("Storage"): return name
            if (mod, name) in (("collections", "OrderedDict"), ("_codecs", "encode")) or mod.startswith("numpy"): return super().find_class(mod, name)
            raise pickle.UnpicklingError(mod + "." + name)

        def persistent_load(self, pid): return np.frombuffer(z.read(f"{root}/data/{pid[2]}"), T[pid[1]])
    return Up(z.open(f"{root}/data.pkl")).load()


def operator(d, F):
    """Fourier neural operator: lifting, four layers of (filter in frequency + pointwise map), projection.  F: time x inputs."""
    from scipy.special import erf
    gelu = lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2)))
    s = {k: v.astype(float) for k, v in d["state"].items()}; n = len(F); lin = lambda p, x: s[p + ".weight"][:, :, 0] @ x + s[p + ".bias"][:, None]
    x = lin("lift", np.vstack([(F / d["F_scale"]).T, np.linspace(0, 1, n)])); layers = len({k.split(".")[1] for k in s if k.startswith("blocks")})
    for b in range(layers):
        p = f"blocks.{b}"; R = s[p + ".spectral.wr"] + 1j * s[p + ".spectral.wi"]; X = np.fft.rfft(x, axis=1); m = min(len(R), X.shape[1]); Y = np.zeros_like(X)
        Y[:, :m] = np.einsum("ik,kio->ok", X[:, :m], R[:m]); x = gelu(np.fft.irfft(Y, n=n, axis=1) + lin(p + ".skip", x))
    return (lin("proj.2", gelu(lin("proj.0", x)))).T * d["q_scale"]


def newmark(M, C, K, F, dt):
    """Average acceleration; F: time x unknowns, start at rest."""
    q = np.zeros_like(F); v = np.zeros(F.shape[1]); a = np.linalg.solve(M, F[0]); S = np.linalg.inv(K + 4 / dt ** 2 * M + 2 / dt * C)
    for i in range(len(F) - 1):
        q[i + 1] = S @ (F[i + 1] + M @ (4 / dt ** 2 * q[i] + 4 / dt * v + a) + C @ (2 / dt * q[i] + v))
        an = 4 / dt ** 2 * (q[i + 1] - q[i]) - 4 / dt * v - a; v = v + dt / 2 * (a + an); a = an
    return q


LOADS = ("tone_5Hz", "tone_100Hz", "Fm1", "Fr1")


def response():
    z = np.load(FRI / "cache" / "fom_results.npz"); d = weights(FRI / "cache" / "frino_default.pt"); k = 3; dt = float(z["dt"]); names = [str(s) for s in z["names"]]
    M, C, K, Fr = z["Mr"][:k, :k], z["Cr"][:k, :k], z["Kr"][:k, :k], z["Fr"][:k]; tip = z["V"][int(z["load_dof"]), :k]
    stored = json.load(open(FRI / "results" / "frino_default" / "errors.json"))["rows"]; out = dict(t=z["t"])
    for nm in LOADS:
        F = z["forces"][names.index(nm)][:, None] * Fr; ref = newmark(M, C, K, F, dt); p = operator(d, F); e = np.linalg.norm(p - ref) / np.linalg.norm(ref)
        print(nm, "error %.4e, stored %.4e" % (e, stored[nm]["fine_rom"])); out[nm] = np.array([ref @ tip, p @ tip]); out[nm + "_err"] = e
    np.savez_compressed(CACHE / "ch16_response.npz", **out)


# ----------------------------------------------------------------------------------------------------------------------- pictures
def greedy():
    h = json.load(open(ROPE / "results" / "rope_results_L1.json"))["greedy_eta"]; fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), layout="constrained")
    for a, t, k in zip(ax, ("(a) displacement, $H^1$ norm", "(b) displacement, 2-norm", "(c) contact force, 2-norm"), ("uH1", "u2", "lam2")):
        it = np.arange(1, len(h["hr_" + k]) + 1); a.semilogy(it, 100 * np.array(h["hr_" + k]), color=ORANGE, label="hybrid"); a.semilogy(it, 100 * np.array(h["pb_" + k]), color=BLUE, label="projection (PB)")
        if k == "lam2": a.semilogy(it, 100 * np.array(h["hr_rec2"]), ":", color=ORANGE, lw=1.6, label="hybrid, reconstructed")
        a.set_title(t); a.set_xlabel("greedy iteration"); a.set_xticks([0, 10, 20, 30, 40, 50])
    ax[0].set_ylabel("mean error (%)"); H = ax[2].get_legend_handles_labels(); fig.legend(*H, loc="outside lower center", ncol=3); save(fig, "ch16_greedy_first")


def errmaps():
    z = np.load(CACHE / "ch16_maps.npz"); m1, m2 = np.unique(z["grid"][:, 0]), np.unique(z["grid"][:, 1])
    for key, name, pts in (("regular", "ch16_errmap_regular", z["snaps"]), ("greedy", "ch16_errmap_greedy", z["selected"])):
        fig, ax = plt.subplots(1, 3, figsize=(W, 2.1), layout="constrained", sharey=True)
        for a, E, t in zip(ax, z[key], ("(a) displacement", "(b) force on the RID", "(c) force, reconstructed")):
            c = a.contourf(m1, m2, E.reshape(len(m1), len(m2)).T, levels=np.linspace(0, E.max(), 21), cmap="viridis"); c.set_rasterized(True); a.grid(False)
            b = fig.colorbar(c, ax=a, ticks=matplotlib.ticker.MaxNLocator(5), pad=0.02, aspect=22); b.ax.set_title("%", fontsize=8, pad=3)
            a.plot(*pts.T, "+", color="#ff5544", ms=3.6, mew=0.8); a.set_title(t); a.set_xlabel(r"$\mu_1$"); a.set_xticks([0.05, 0.15, 0.25])
        ax[0].set_ylabel(r"$\mu_2$"); save(fig, name)


def reference():
    fig, ax = plt.subplots(2, 3, figsize=(W, 3.5), layout="constrained")
    for j, (c, t) in enumerate(((1, "Case 1, 50 m/s"), (2, "Case 2, 20 m/s"), (3, "Case 3, 15 m/s"))):
        z = np.load(PINN / f"ref_case{c}.npz"); s = 1e3 if abs(z["u_an"]).max() < 0.1 else 1.0; i = len(z["x"]) // 2; a = ax[0, j]
        a.plot(z["t"], s * z["u_an"][i], color="k", lw=2.4, alpha=0.3, label="analytical"); a.plot(z["t"], s * z["u_fe"][i], color=BLUE, label="finite elements, Newmark")
        a.plot(z["t"], s * z["u_fd"][i], "--", color=ORANGE, label="0 to 5 Hz only"); a.set_title(t); e = s * (z["u_fd"] - z["u_an"]); v = abs(e).max(); a.set_xlabel("time (s)")
        print("case", c, "x mid", z["x"][i], "peak", s * abs(z["u_an"][i]).max(), "fe-an", abs(s * (z["u_fe"] - z["u_an"])).max(), "band error", v)
        b = ax[1, j]; q = b.contourf(z["t"], z["x"], e, levels=np.linspace(-v, v, 21), cmap="RdBu_r"); q.set_rasterized(True); b.grid(False); b.set_xlabel("time (s)")
        f = fig.colorbar(q, ax=b, ticks=matplotlib.ticker.MaxNLocator(4), pad=0.02, aspect=20); f.ax.set_title("mm", fontsize=8, pad=3)
    ax[0, 0].set_ylabel("deflection at mid-span (mm)"); ax[1, 0].set_ylabel("position (m)"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, "ch16_pinn_reference")


def responses():
    z = np.load(CACHE / "ch16_response.npz"); t = z["t"]; fig, ax = plt.subplots(3, 4, figsize=(W, 4.5), layout="constrained", height_ratios=[1.6, 1, 1.4])
    for j, (nm, lab) in enumerate(zip(LOADS, ("5 Hz", "100 Hz", "Fm1", "Fr1"))):
        r, p = z[nm]; a, b, c = ax[:, j]; a.plot(t, r, color="k", lw=1.5, label="reference"); a.plot(t, p, color=ORANGE, lw=0.9, label="operator")
        a.set_title("%s: error %s\u2009%%" % (lab, "%.1f" % (100 * z[nm + "_err"]) if z[nm + "_err"] < 0.1 else "%.0f" % (100 * z[nm + "_err"]))); b.plot(t, p - r, color=BLUE, lw=0.8)
        f = np.fft.rfftfreq(len(t), t[1] - t[0]); w = f <= 200
        for y, col, l in ((r, "k", 1.5), (p, ORANGE, 0.9)): c.semilogy(f[w], 2 * abs(np.fft.rfft(y))[w] / len(t), color=col, lw=l)
        for q in (a, b): q.set_xticks([0, 0.2, 0.4]); q.locator_params(axis="y", nbins=4)
        a.tick_params(labelbottom=False); b.set_xlabel("time (s)"); c.set_xlabel("frequency (Hz)"); c.set_xticks([0, 100, 200])
        c.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
    ax[0, 0].set_ylabel("tip (mm)"); ax[1, 0].set_ylabel("difference (mm)"); ax[2, 0].set_ylabel("amplitude (mm)"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, "ch16_operator_response")


def hyper():
    s = {r["tag"]: r for r in csv.DictReader(open(FRI / "results" / "sweeps.csv"))}; fig, ax = plt.subplots(2, 3, figsize=(W, 3.6), layout="constrained", sharex="col", height_ratios=[1.5, 1])
    for j, (key, val, lab) in enumerate((("res", (64, 128, 256, 512, 1024, 2048), "points per excitation"), ("width", (16, 32, 64, 128, 256), "network width"), ("order", (3, 10, 20), "modes of the ROM"))):
        for q, l, col, m in (("low_fine", "5 to 20 Hz", BLUE, "o"), ("high_fine", "95 to 110 Hz", ORANGE, "s"), ("multi_fine", "multi-frequency", GREEN, "^")):
            ax[0, j].plot(val, [100 * float(s[f"{key}_{v}"][q]) for v in val], "-" + m, ms=3.8, color=col, label=l)
        ax[1, j].plot(val, [float(s[f"{key}_{v}"]["train_s"]) for v in val], "-o", ms=3.8, color=GREY)
        for a in ax[:, j]:
            a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(val, [str(v) for v in val]); a.minorticks_off()
        ax[0, j].set_ylim(1, 200); ax[0, j].set_yticks([1, 10, 100], ["1", "10", "100"]); ax[1, j].set_ylim(15, 500); ax[1, j].set_yticks([20, 100, 400], ["20", "100", "400"]); ax[1, j].set_xlabel(lab)
    ax[0, 0].set_ylabel("mean error (%)"); ax[1, 0].set_ylabel("training time (s)"); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3); save(fig, "ch16_operator_hyper")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    for part in sys.argv[1:] or ("maps", "response", "greedy", "errmaps", "reference", "responses", "hyper"):
        globals()[part]()
