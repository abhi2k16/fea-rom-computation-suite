# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field DCB / ENF / MMB delamination benchmarks (item 231 remainder, feeds 159).

A homogeneous isotropic phase-field crack does not stay on the mid-plane under
shear (ENF/MMB kink), so the interface is modelled as a *weak plane*: a band of
elements with ``|y_c| <= band*ell`` carries the interface toughness ``G_Ic`` and
all other elements ``bulk_factor * G_Ic`` (element-wise ``Gc`` in
:class:`PhaseFieldFE`).  The band raises the dissipated energy well above
``G_Ic`` (about 1.5 times for ``band=1``, ``bulk_factor=10``, ``h = ell/5``) unless the band toughness is
corrected with ``effective_gc``; results are reported as ratios to an LEFM reference.

Recommended settings for a growing crack: ``ell`` + ``window`` mesh, ``band=1``, ``split="amor"``,
``effective_gc="williams"`` (mode I) or ``"mode2"`` with ``gc_strip=True``, ``row_bias=0.01``,
``irreversibility="bound"`` and ``solver="monolithic"``.  Even then the load curve lies below LEFM until
``ell`` is much smaller than ``h``: the diffuse crack softens the inner faces of the arms.

LEFM reference (one routine for all three cases): with the displacement pattern
fixed, the stiffness ``K(a) = F/amp`` of the *elastic* slit model is computed on
meshes with crack lengths ``a -+ da`` and ``G = -1/2 amp^2 dK/da / B``; the
critical amplitude is ``amp_c = sqrt(2 G_Ic / (-dK/da))``.  The closed-form beam
theory values of ``delamination.py`` are reported next to it (DCB and ENF).

Cases (mm, kN; plane strain, nu = 0 so E' = E; unit thickness):

- ``dcb``: total thickness ``2h``, length ``L``; outer corner nodes at the
  crack mouth displaced by ``+-amp``; far end clamped.
- ``enf``: length ``2L``; roller supports at both bottom ends, central top node
  displaced by ``-amp`` (3 point bend); frictionless contact on the slit.
- ``mmb``: ENF supports and central load plus mouth opening ``+-ratio*amp``
  (displacement-ratio MMB).  The mode ratio follows from the elastic FE forces
  by superposition (pure-DCB compliance derivative for the mouth force, pure-ENF
  one for the mid-span force, including the support reaction on the lower arm;
  ``G_cross = G_Ic - G_I - G_II`` is a check and should be close to 0); it is *not* the lever-loaded MMB of ASTM D6671,
  whose load ratio is force-controlled.

References (methods in this module are adopted from)
----------------------------------------------------
- Reeder & Crews (1990) J. Compos. Technol. Res. 12:12 (MMB test, mode split).
- Fear, Wang & Harvey (2025); Fear & Harvey (2026) (band toughness correction, see
  ``phase_field_effective_toughness``).
- Bourdin, Francfort & Marigo (2000); Miehe et al. (2010) (phase-field model).
- Hossain et al. (2014) / Tanne et al. (2018): phase-field with weak
  interface / heterogeneous toughness; Verhoosel & de Borst (2013).
"""
from __future__ import annotations

import time

import numpy as np

from .delamination import (dcb_critical_load, dcb_compliance, enf_critical_load,
                           enf_compliance)
from .fracture import slit_rectangle_mesh
from .phase_field import PhaseFieldFE, run_displacement_control
from .phase_field_benchmarks import BenchmarkRecord

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def _mesh(kind, L, h, a0, dx, dy, slit=True):
    Lx = L if kind == "dcb" else 2.0 * L
    nx = int(round(Lx / dx))
    ny = int(round(2.0 * h / dy))
    if ny % 2:
        ny += 1
    if abs(a0 / (Lx / nx) - round(a0 / (Lx / nx))) > 1e-9:
        raise ValueError("a0 must lie on a grid line (a0 / dx integer)")
    if not slit:
        xs, ys = np.linspace(0.0, Lx, nx + 1), np.linspace(-h, h, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        nodes = np.c_[X.ravel(), Y.ravel()]
        idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
        el = np.c_[idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()]
        return nodes, el, []
    return slit_rectangle_mesh(0.0, Lx, -h, h, nx, ny, (0.0, a0))


def _fill(length, h0, growth=1.25, hmax=2.0):
    """Cell sizes starting near ``h0``, growing by ``growth`` up to ``hmax``, summing to ``length``."""
    if length <= 1e-12:
        return np.zeros(0)
    c, hc = [], h0
    while sum(c) < length:
        hc = min(hc * growth, hmax)
        c.append(hc)
    c = np.array(c)
    return c * (length / c.sum())


def _window_grid(kind, L, h, xc, ell, n_ell, window):
    """Grid lines (xs, ys, spacing) of the windowed mesh; ``x = xc`` and mid-span are grid lines."""
    hf = ell / n_ell
    nl, nr = int(round(window[0] / hf)), int(round(window[1] / hf))
    x0, x1 = xc - nl * hf, xc + nr * hf
    if x0 < 0 or x1 > L:
        raise ValueError("window must lie inside the specimen (left of mid-span for ENF/MMB)")
    left = x0 - np.cumsum(_fill(x0, hf))
    core = xc + hf * np.arange(-nl, nr + 1)
    r = _fill(L - x1, hf)
    right = x1 + np.cumsum(r)
    parts = [left[::-1], core, right]
    if kind != "dcb":
        parts.append(L + np.cumsum(_fill(L, r[-1] if len(r) else hf)))
    xs = np.concatenate(parts)
    xs[0] = 0.0
    xs[-1] = L if kind == "dcb" else 2.0 * L
    yf = hf * np.arange(2 * n_ell + 1)
    if yf[-1] >= h:
        raise ValueError("2 ell must be smaller than the arm thickness h")
    yp = np.r_[yf, yf[-1] + np.cumsum(_fill(h - yf[-1], hf, 1.3, h / 4))]
    yp[-1] = h
    if kind != "dcb":
        xs[np.argmin(np.abs(xs - L))] = L
    return xs, np.r_[-yp[:0:-1], yp], hf


def _slit_pairs(nodes, el, a):
    """Upper / lower node pairs of the slit y = 0, 0 <= x < a, with tributary lengths."""
    cen = nodes[el].mean(axis=1)[:, 1]
    on = (np.abs(nodes[:, 1]) < 1e-9) & (nodes[:, 0] < a - 1e-9)
    def side(mask):
        n = np.unique(el[mask])
        n = n[on[n]]
        return n[np.argsort(nodes[n, 0])]
    up, lo = side(cen > 0), side(cen < 0)
    if len(up) != len(lo) or not np.allclose(nodes[up, 0], nodes[lo, 0]) or np.any(up == lo):
        raise ValueError("slit faces do not match")
    x = np.r_[nodes[up, 0], a]
    seg = np.diff(x)
    return up, lo, 0.5 * (seg + np.r_[0.0, seg[:-1]])


def _bcs(kind, nodes, L, h, patch, ratio, mouth_patch=0.0):
    """Fixed dofs/values, load dofs and unit pattern.  Returns dict."""
    tol = 1e-9
    def node(x, y):
        # outer-surface node (unique: crack faces are at y = 0)
        return int(np.flatnonzero((abs(nodes[:, 0] - x) < tol) & (abs(nodes[:, 1] - y) < tol))[0])
    top0, bot0 = node(0.0, h), node(0.0, -h)
    mt = np.flatnonzero((abs(nodes[:, 1] - h) < tol) & (nodes[:, 0] <= mouth_patch + tol))
    mb = np.flatnonzero((abs(nodes[:, 1] + h) < tol) & (nodes[:, 0] <= mouth_patch + tol))
    Lx = L if kind == "dcb" else 2.0 * L
    if kind == "dcb":
        far = np.flatnonzero(nodes[:, 0] > Lx - tol)
        fixed = np.r_[2 * far, 2 * far + 1]
        load = np.r_[2 * mt + 1, 2 * mb + 1]
        pat = np.r_[np.ones(len(mt)), -np.ones(len(mb))]
        return fixed, load, pat, {"mouth": slice(0, len(load))}
    s0, s1 = node(0.0, -h), node(Lx, -h)
    fixed = np.array([2 * s0 + 1, 2 * s1 + 1, 2 * s1])
    top = np.flatnonzero((abs(nodes[:, 1] - h) < tol) & (abs(nodes[:, 0] - L) <= patch + tol))
    mid = 2 * top + 1
    if kind == "enf":
        return fixed, mid, -np.ones(len(mid)), {"mid": slice(0, len(mid))}
    # mmb: mid-span load (down) + mouth opening (ratio * amp)
    load = np.r_[mid, 2 * mt + 1, 2 * mb + 1]
    pat = np.r_[-np.ones(len(mid)), ratio * np.ones(len(mt)), -ratio * np.ones(len(mb))]
    return fixed, load, pat, {"mid": slice(0, len(mid)), "mouth_top": slice(len(mid), len(mid) + len(mt)),
                              "mouth": slice(len(mid), len(mid) + len(mt))}


def build_delamination(kind="dcb", L=50.0, h=1.5, a0=None, dy_div=8, aspect=1.1,
                       ell_over_dy=2.0, E=135.0, nu=0.0, G_Ic=2.8e-4,
                       bulk_factor=10.0, band=1.0, model="AT2", split="spectral",
                       ratio=1.0, patch=None, k=1e-8, grade=1.0, mouth_patch=0.0, grade_x=1.0, x_center=None, precrack="slit", irreversibility="history", GIIc_ratio=None, ft=None,
                       effective_gc=None, equiv="rankine", rho_c=None,
                       protect_width=None, protect_factor=100.0, contact=None, nx=None, assumed_shear=True,
                       ell=None, window=None, gc_strip=False, row_bias=0.0,
                       gc_offset_rows=0, mode_mix=None):
    """Build a phase-field delamination model.

    ``dy = h / dy_div``; ``dx`` is ``~aspect*dy`` adjusted so ``a0`` and the
    length are integer multiples (``nx`` fixes the number of x-elements).
    ``ell = ell_over_dy * dy``.  ``contact`` puts frictionless unilateral contact
    on the slit faces (default: on for ENF/MMB, where the faces otherwise
    interpenetrate and the specimen is not an ENF; off for DCB).
    ``window=(left, right)`` with ``ell`` builds a mesh with uniform spacing
    ``ell/ell_over_dy`` for ``a_c - left <= x <= a_c + right`` (``a_c = x_center``, default ``a0``)
    and ``|y| <= 2 ell``, coarsening geometrically outside, so that a *growing* crack stays resolved
    (``dy_div, aspect, grade, grade_x, nx`` are then ignored; ``grade``/``grade_x`` refine the initial tip only).
    ``effective_gc``: ``"williams"`` (mode I), ``"mode2"`` (mode II), ``"mixed"`` with
    ``mode_mix = G_II / G``, other methods of
    ``effective_toughness`` or a number ``G_band / G_Ic``; ``gc_strip=True`` includes the broken element row and
    ``gc_offset_rows=1`` a crack one element row off the band centre (seen in every mixed-mode MMB run with ``band=1``).
    ``row_bias`` (e.g. 0.01) lowers the toughness of the first element row above the interface by that
    fraction.  On a mesh symmetric about y = 0 the coupled Newton solver otherwise stays on a symmetric,
    higher-energy solution that breaks two element rows instead of one.
    ``assumed_shear`` removes the bending (shear) locking of long Quad4 elements.  Returns
    ``(model, fixed, load, pattern, info, record)``.
    """
    if kind not in ("dcb", "enf", "mmb"):
        raise ValueError("kind must be 'dcb', 'enf' or 'mmb'")
    a0 = (25.0 if kind == "dcb" else 0.6 * L) if a0 is None else float(a0)
    if precrack not in ("slit", "phase"):
        raise ValueError("precrack must be 'slit' or 'phase'")
    if window is not None:
        if ell is None:
            raise ValueError("window needs ell")
        xs, ys, hf = _window_grid(kind, L, h, a0 if x_center is None else float(x_center), float(ell),
                                  int(round(ell_over_dy)), window)
        ia = int(np.argmin(np.abs(xs - a0)))
        if abs(xs[ia] - a0) > 1e-6:
            raise ValueError("a0 must be a grid line of the window mesh")
        best, ny = len(xs) - 1, len(ys) - 1
        nodes, el, tips = _mesh(kind, best * (1.0 if kind == "dcb" else 0.5), ny / 2.0, float(ia), 1.0, 1.0,
                                slit=(precrack == "slit"))                  # index space, then map to xs, ys
        nodes = np.c_[xs[np.rint(nodes[:, 0]).astype(int)], ys[np.rint(nodes[:, 1] + ny / 2.0).astype(int)]]
        dx = dy = dxi = hf
        a_phys = float(xs[ia])
    else:
        dy = h / dy_div
        Lx = L if kind == "dcb" else 2.0 * L
        # choose nx so that dx ~ aspect*dy and a0 is on a grid line
        nx0 = int(round(Lx / (aspect * dy)))
        best = None
        for n_ in ([int(nx)] if nx is not None else range(max(nx0 - 40, 4), nx0 + 41)):
            r = a0 * n_ / Lx
            if abs(r - round(r)) < 1e-9 and (best is None or abs(n_ - nx0) < abs(best - nx0)):
                best = n_
        if best is None:
            raise ValueError("no grid with a0 on a grid line near the requested aspect")
        dx = Lx / best
        nodes, el, tips = _mesh(kind, L, h, a0, dx, dy, slit=(precrack == "slit"))
        if grade != 1.0:
            sgn = np.sign(nodes[:, 1])
            nodes[:, 1] = h * sgn * (np.abs(nodes[:, 1]) / h) ** grade   # refine towards y = 0
            dy = h * (1.0 / dy_div) ** grade                              # finest y-spacing
        dxi = dx
        a_phys = a0
        if grade_x != 1.0:
            xc = a0 if x_center is None else float(x_center)
            def fmap(xi):
                xi = np.asarray(xi, float)
                out = xi.copy()
                lf, rt = xi < xc - 1e-12, xi > xc + 1e-12
                out[lf] = xc - xc * ((xc - xi[lf]) / xc) ** grade_x            # refine towards x = xc
                out[rt] = xc + (Lx - xc) * ((xi[rt] - xc) / (Lx - xc)) ** grade_x
                return out
            nodes[:, 0] = fmap(nodes[:, 0])
            a_phys = float(fmap(np.array([a0]))[0])
            if kind != "dcb":                                                 # keep a grid line at mid-span
                gx = np.unique(np.round(nodes[:, 0], 12))
                xn = gx[np.argmin(np.abs(gx - L))]
                if abs(xn - a_phys) > 1e-9:
                    nodes[np.abs(nodes[:, 0] - xn) < 1e-9, 0] = L
            ux = np.unique(np.round(nodes[:, 0], 12))
            dx = float(np.min(np.diff(ux)))                                   # finest x-spacing
        ell = ell_over_dy * max(dy, dx)
    cen = nodes[el].mean(axis=1)
    G_band = G_Ic
    if effective_gc is not None:
        # pre-computed effective band toughness (mode I): Fear, Wang & Harvey 2025 / Hansen-Doerr 2019
        from .phase_field_effective_toughness import effective_toughness
        if isinstance(effective_gc, str):
            G_band = effective_toughness(G_Ic, bulk_factor * G_Ic, ell, band * ell, nu=nu, method=effective_gc,
                                         strip=dy if gc_strip else 0.0, model=model.upper(),
                                         offset=gc_offset_rows * dy, mode_mix=mode_mix)
        else:
            G_band = float(effective_gc) * G_Ic
    Gc = np.where(np.abs(cen[:, 1]) <= band * ell + 1e-12, G_band, bulk_factor * G_Ic)
    if row_bias:
        yc = cen[:, 1]
        Gc = np.where((yc > 0) & (yc < dy), Gc * (1.0 - row_bias), Gc)
    patch = 0.0 if patch is None else float(patch)      # point load; a wide rigid patch clamps the mid-span rotation
    fixed, load, pat, sl = _bcs(kind, nodes, L, h, patch, ratio, mouth_patch)
    if protect_width is not None:
        # undamageable pad: raise the toughness (and hence the strength) of the elements within
        # ``protect_width`` of the load / support nodes, to keep load-introduction damage out of the benchmark
        bc_nodes = np.unique(np.r_[np.asarray(fixed) // 2, np.asarray(load) // 2])
        near = np.zeros(len(el), bool)
        for xb in np.unique(np.round(nodes[bc_nodes, 0], 9)):
            near |= np.abs(cen[:, 0] - xb) <= protect_width
        Gc = np.where(near & (np.abs(cen[:, 1]) > band * ell + 1e-12), Gc * protect_factor, Gc)
    m = PhaseFieldFE(nodes, el, E, nu, Gc, ell, model=model, split=split, k=k,
                     irreversibility=irreversibility, GIIc_ratio=GIIc_ratio, ft=ft, equiv=equiv, rho_c=rho_c)
    if assumed_shear:
        m.use_assumed_shear()
    contact = (kind != "dcb") if contact is None else bool(contact)
    if contact and precrack == "slit":
        up, lo, w = _slit_pairs(nodes, el, a_phys)
        m.set_contact(up, lo, w, 10.0 * E / h)
    if precrack == "phase":
        m.initialize_crack((0.0, 0.0), (a_phys, 0.0))
    m.gamma0 = m.crack_surface()
    info = {"kind": kind, "L": L, "h": h, "a0": a_phys, "xi_a0": a0, "nx": best, "contact": contact and precrack == "slit", "dxi": dxi, "dx": dx, "dy": dy, "ell": ell,
            "E": E, "nu": nu, "G_Ic": G_Ic, "bulk_factor": bulk_factor, "band": band,
            "ratio": ratio, "G_band": G_band, "slices": sl, "tip": np.array([a_phys, 0.0])}
    rec = BenchmarkRecord(
        name=f"delamination-{kind}", loading=kind, model=model.upper(), split=split,
        irreversibility=irreversibility, solver="", E=E, nu=nu, Gc=G_Ic, ell=ell, h=max(dx, dy),
        h_over_ell=max(dx, dy) / ell, element="Quad4 (2x2 Gauss)", n_elements=len(el),
        precrack=("geometric slit (duplicated nodes)" if precrack == "slit" else "phase-field d=1 on the crack line"), plane="strain", k_residual=k,
        tolerances={}, schedule={})
    return m, fixed, load, pat, info, rec


def _elastic_stiffness(kind, a, build_kw, full=False):
    """K = F/amp of the elastic slit model with crack length ``a`` (d = 0).

    Frictionless contact without initial gap is positively homogeneous, so F stays proportional to amp."""
    m, fixed, load, pat, info, _ = build_delamination(kind, a0=a, **build_kw)
    pd = np.r_[fixed, load]
    pv = np.r_[np.zeros(len(fixed)), pat]
    U = np.zeros(2 * m.nn)
    U[pd] = pv
    U, _, ok = m._newton_u(U, np.zeros(m.nn), pd, m._free(pd), 1e-7, 100)     # Newton: contact is unilateral
    if not ok:
        raise RuntimeError("elastic contact solve did not converge")
    f = m.assemble_u(U, np.zeros(m.nn), want_K=False)
    if full == "a":
        return float(f[load] @ pat), info["a0"]
    if full:
        return float(f[load] @ pat), f[load], info
    return float(f[load] @ pat)


def lefm_reference(kind="dcb", da_cells=2, **kw):
    """LEFM onset from the elastic compliance method on the same mesh family.

    Crack lengths ``a +- da`` are neighbouring grid lines of the (possibly
    x-graded) grid: the grading map is centred at the nominal tip (``x_center``)
    and the physical increments are read from the mapped meshes.
    Returns ``{K, dK_da, amp_c, force_c}`` (``G = -1/2 amp^2 dK/da``),
    plus the beam-theory values for DCB/ENF (``beam_force_c``; DCB load is the
    force on one arm, ENF the mid-span load); for MMB ``GI``, ``GII``,
    ``G_cross`` and ``mode_ratio_GII_over_G`` by FE superposition.
    """
    kw = dict(kw)
    L = kw.get("L", 50.0)
    h = kw.get("h", 1.5)
    E = kw.get("E", 135.0)
    G = kw.get("G_Ic", 2.8e-4)
    a0 = kw.pop("a0", None)
    a0 = (25.0 if kind == "dcb" else 0.6 * L) if a0 is None else a0
    kw["x_center"] = a0
    kw["precrack"] = "slit"      # sharp-crack LEFM reference
    m, *_rest, info, _ = build_delamination(kind, a0=a0, **kw)
    kw["nx"] = info["nx"]                    # same grid for every crack length, else K(a) jumps
    da = da_cells * info["dxi"]
    K0, fl, info0 = _elastic_stiffness(kind, a0, kw, full=True)
    Kp, ap = _elastic_stiffness(kind, a0 + da, kw, full="a")
    Km, am = _elastic_stiffness(kind, a0 - da, kw, full="a")
    a_phys = info0["a0"]
    dK = (Kp - Km) / (ap - am)
    out = {"K": K0, "dK_da": dK, "a_phys": a_phys}
    if dK < 0:
        amp_c = float(np.sqrt(2.0 * G / (-dK)))
        out.update(amp_c=amp_c, force_c=K0 * amp_c)
    if kind == "dcb":
        out["beam_force_c"] = dcb_critical_load(G, a_phys, E, h)
    elif kind == "enf":
        out["beam_force_c"] = enf_critical_load(G, a_phys, E, h)
    elif kind == "mmb" and "amp_c" in out:
        sl = info0["slices"]
        fl = fl * out["amp_c"]                      # forces at LEFM onset
        Pm, Pi = float(np.sum(fl[sl["mid"]])), float(np.sum(fl[sl["mouth"]]))
        # per-mode G by FE superposition: pure DCB (mouth force) and pure ENF (mid force)
        base = {k: v for k, v in kw.items() if k not in ("ratio",)}
        GI = GII = float("nan")
        res = {}
        # The support under the mouth pushes only on the lower arm (|P_mid|/2).  Relative to a true ENF,
        # where contact shares it equally, that is an extra closing mode-I pair |P_mid|/4 (P_mid < 0).
        for kd, P in (("dcb", max(Pi + 0.25 * Pm, 0.0)), ("enf", Pm)):
            bkw = dict(base)
            bkw["L"] = L
            Kc = _elastic_stiffness(kd, a0, bkw)
            Kcp, acp = _elastic_stiffness(kd, a0 + da, bkw, full="a")
            Kcm, acm = _elastic_stiffness(kd, a0 - da, bkw, full="a")
            dKc = (Kcp - Kcm) / (acp - acm)
            # DCB: K = 2F/amp; ENF: K = F/amp  ->  amp = F_total / K
            amp = (2.0 * P if kd == "dcb" else P) / Kc
            res[kd] = -0.5 * amp ** 2 * dKc
        GI, GII = res["dcb"], res["enf"]
        out.update(P_mouth=Pi, P_mid=Pm, GI=GI, GII=GII, G_cross=G - GI - GII,
                   mode_ratio_GII_over_G=GII / (GI + GII))
    return out


def crack_extension(m):
    """Crack extension from the crack-density integral, ``Gamma - Gamma_0``
    (Kristensen et al. 2021, eq. 2.12); includes diffuse growth, not only d > 0.9."""
    return float(m.crack_surface() - m.gamma0)


def crack_length(m, info, threshold=0.9):
    """Largest x of nodes with d > threshold inside the weak band (|y| <= 1.5 ell)."""
    sel = (m.d > threshold) & (np.abs(m.nodes[:, 1]) <= 1.5 * info["ell"])
    return float(m.nodes[sel, 0].max()) if sel.any() else float(info["a0"])


def run_delamination(kind="dcb", schedule=None, n_steps=40, amp_max_over_c=1.5,
                     refine_near=(0.85, 1.25), n_fine=40, solver="staggered",
                     tol_energy=1e-6, tol_d=1e-4, tol_res=1e-8, run_kw=None, **build_kw):
    """Run one case; returns ``(record, curves, model)``.

    ``record.results``: peak force/amp, LEFM reference (``lefm``), ratios
    ``peak_force/force_c`` and ``peak_amp/amp_c``, crack length at the end, and
    for ENF/MMB the force-based mode ratio at the peak.  Default schedule:
    ``n_steps`` coarse steps up to ``amp_max_over_c*amp_c`` with ``n_fine``
    extra steps inside ``refine_near * amp_c``.
    """
    lef = lefm_reference(kind, **build_kw)
    run_kw = {} if run_kw is None else dict(run_kw)
    bk = dict(build_kw)
    if solver in ("monolithic", "bfgs"):
        bk.setdefault("irreversibility", "bound")
    bk.setdefault("x_center", bk.get("a0", 25.0 if kind == "dcb" else 0.6 * bk.get("L", 50.0)))
    m, fixed, load, pat, info, rec = build_delamination(kind, **bk)
    if schedule is None:
        c = lef["amp_c"]
        coarse = np.linspace(0, amp_max_over_c * c, n_steps + 1)[1:]
        fine = np.linspace(refine_near[0], refine_near[1], n_fine) * c
        schedule = np.unique(np.round(np.r_[coarse, fine] / c, 9)) * c     # no near-duplicate steps
    schedule = np.asarray(schedule)
    rec.solver = solver
    rec.tolerances = {"energy": tol_energy, "damage": tol_d, "residual": tol_res}
    rec.schedule = {"n_steps": int(len(schedule)), "last": float(schedule[-1]),
                    "min_increment": float(np.min(np.diff(np.r_[0, schedule])))}
    t0 = time.time()
    kw = dict(tol_energy=tol_energy, tol_d=tol_d, tol_res=tol_res) \
        if solver == "staggered" else dict(tol_res=tol_res)
    r = run_displacement_control(m, fixed, load, pat, schedule, solver=solver, **kw, **run_kw)
    wall = time.time() - t0
    f, a = r["force"], r["amp"]
    ip = int(np.argmax(f))
    sl = info["slices"]
    res = {"failed": bool(r["failed"]), "fail_amp_over_c": (float(r["fail_amp"]) / lef["amp_c"]) if r["failed"] and "amp_c" in lef else None, "peak_force": float(f[ip]), "peak_amp": float(a[ip]),
           "final_crack_length": crack_length(m, info), "crack_extension_density": crack_extension(m),
           "a0": info["a0"],
           "total_iterations": int(np.sum(r["iters"])), "wall_seconds": wall,
           "lefm": lef}
    if "amp_c" in lef:
        res["peak_amp_over_lefm"] = res["peak_amp"] / lef["amp_c"]
        res["peak_force_over_lefm"] = res["peak_force"] / lef["force_c"]
    rec.results = res
    return rec, {"amp": a, "force": f, "elastic": r["elastic"], "fracture": r["fracture"],
                 "iters": r["iters"]}, m


def apparent_toughness(curves, kind="dcb", a_span=10.0, a_step=0.25, **build_kw):
    """Apparent toughness along a phase-field load curve, ``G_app / G_Ic``.

    For every point of ``curves['amp'], curves['force']`` the model stiffness
    ``K = F/amp`` is mapped to an effective crack length ``a_eff`` through the
    elastic slit stiffness curve ``K(a)`` (compliance method, same mesh family,
    x-grid centred at the nominal tip) and ``G_app = -1/2 amp^2 dK/da`` there.
    A correct phase-field model gives ``G_app / G_Ic = 1`` while the crack grows.
    Returns ``dict(amp, a_eff, G_ratio)``; points outside the tabulated range of
    ``a`` give NaN.
    """
    kw = dict(build_kw)
    a0 = kw.pop("a0", None)
    L = kw.get("L", 50.0)
    a0 = (25.0 if kind == "dcb" else 0.6 * L) if a0 is None else a0
    G = kw.get("G_Ic", 2.8e-4)
    kw["x_center"] = a0
    kw["precrack"] = "slit"
    for k in ("effective_gc", "GIIc_ratio", "ft", "model", "irreversibility"):
        kw.pop(k, None)
    _, _, _, _, info0, _ = build_delamination(kind, a0=a0, **kw)
    dxi = info0["dxi"]
    kw["nx"] = info0["nx"]
    Ks, As = [], []
    stride = max(1, int(round(a_step / max(dxi, 1e-12))))      # table spacing ~ a_step in the grid index space
    for k in range(-2 * stride, int(a_span / max(dxi, 1e-12)) + 1, stride):
        K, a_ = _elastic_stiffness(kind, a0 + k * dxi, kw, full="a")
        Ks.append(K); As.append(a_)
    Ks, As = np.array(Ks), np.array(As)
    dK = np.gradient(Ks, As, edge_order=2)
    amp = np.asarray(curves["amp"], float)
    Km = np.asarray(curves["force"], float) / np.maximum(amp, 1e-300)
    a_eff = np.interp(-Km, -Ks, As, left=np.nan, right=np.nan)       # Ks decreases with a
    dKa = np.interp(a_eff, As, dK)
    Gr = -0.5 * amp ** 2 * dKa / G
    return {"amp": amp, "a_eff": a_eff, "G_ratio": Gr}
