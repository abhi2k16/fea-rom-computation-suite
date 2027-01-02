# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Self-consistent clustering analysis (SCA) of a periodic cell in plane strain, small strains.

The cell is an image: one phase number per pixel.  Offline, only elastic problems are solved: the strain concentration at
every pixel, k-means clustering of it within each phase, and the interaction tensors ``D_IJ`` (the mean strain in cluster
``I`` due to a uniform stress in cluster ``J``) by FFT with the Green operator of an isotropic reference material.  Online the
unknowns are one strain per cluster, from the clustered Lippmann-Schwinger equation, in increments::

    d_eps_I + sum_J D_IJ : (d_sig_J - C0 : d_eps_J) = d_eps0

with the macroscopic strain or stress prescribed per component.  Any inelastic law with ``update(eps, state, dt)`` works; no
training run with plasticity is needed.

The result depends on the reference material ``C0``:

- ``reference="regression"``: isotropic fit of the macroscopic stress and strain increments, repeated until it settles
  (Liu, Bessa & Liu 2016).  Where the volume hardly changes, only the shear modulus is fitted.
- ``reference="shear"``: the shear modulus is fitted in the same way and the Poisson ratio of ``reference_phase`` is kept.
  On the 60-fibre test cell this gave lower errors than "regression"; it is not from the literature.
- ``reference="tangent"``: isotropic part of the macroscopic tangent of the clustered model (Yu, Kafka & Liu 2019).
- ``reference="fixed"``: the elastic material of one phase throughout.

Softening and damage are outside the method as used here.  Component order ``xx, yy, zz, xy, yz, zx``, engineering shear.

References (methods in this module are adopted from)
----------------------------------------------------
- Liu, Bessa & Liu (2016) Comput. Methods Appl. Mech. Engrg. 306:319.
- Yu, Kafka & Liu (2019) Comput. Methods Appl. Mech. Engrg. 349:339.
- Moulinec & Suquet (1998) Comput. Methods Appl. Mech. Engrg. 157:69 (Lippmann-Schwinger equation and FFT).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["ClusteringCell"]

_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))
_M = np.array([1.0, 1, 1, 0, 0, 0])


def _isotropic(lam, mu):
    return lam * np.outer(_M, _M) + mu * np.diag([2.0, 2, 2, 1, 1, 1])


def _lame(C):
    """Lame constants of the isotropic part of a 6x6 stiffness (engineering shear)."""
    iikk = C[:3, :3].sum()                                                      # C_iikk
    ikik = np.trace(C[:3, :3]) + 2 * np.trace(C[3:, 3:])                        # C_ikik
    mu = (ikik - iikk / 3) / 10
    return iikk / 9 - 2 * mu / 3, mu


def _frequencies(shape):
    """Unit wave vectors ``(3, n1, n2//2+1)`` of the real FFT (zero in the third direction and at the zero frequency)."""
    n1, n2 = shape
    k1 = np.fft.fftfreq(n1) * n1
    k2 = np.fft.rfftfreq(n2) * n2
    k = np.zeros((3, n1, len(k2)))
    k[0], k[1] = np.meshgrid(k1 / 1.0, k2 / 1.0, indexing="ij")
    norm = np.sqrt((k ** 2).sum(axis=0))
    norm[0, 0] = 1.0
    return k / norm


def _green_parts(shape):
    """The two material-independent parts of the Green operator, ``{(a, b): (g1, g2)}`` for ``a <= b``, as strain
    (engineering shear) per stress: ``G = g1 / (4 mu) + g2 * (-(lam + mu) / (mu (lam + 2 mu)))``."""
    n = _frequencies(shape)
    d = np.eye(3)
    out = {}
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, l) in enumerate(_PAIRS):
            if b < a:
                continue
            scale = (2.0 if i != j else 1.0) * (2.0 if k != l else 1.0)
            g1 = d[i, k] * n[j] * n[l] + d[i, l] * n[j] * n[k] + d[j, l] * n[i] * n[k] + d[j, k] * n[i] * n[l]
            g2 = n[i] * n[j] * n[k] * n[l]
            if np.any(g1) or np.any(g2):
                out[a, b] = scale * g1, scale * g2
    return out


def _factors(lam, mu):
    return 1 / (4 * mu), -(lam + mu) / (mu * (lam + 2 * mu))


class ClusteringCell:
    """Clustered reduced cell with the ``step`` / ``run`` / ``tangent`` interface of ``fea_engine.ViscoplasticCell``.

    ``phase``: integer array ``(n1, n2)`` of square pixels, axis 0 along x, axis 1 along y; use odd ``n1, n2``.
    ``materials``: one per phase number, each with ``C`` (6x6) and ``update``, or just a 6x6 stiffness (elastic).
    ``n_clusters``: clusters per phase (an int for all, or one per phase).  ``reference``: see the module text;
    ``reference_phase``: the phase whose elastic constants start (or, if fixed, stay) the reference.

    After each step: ``strain``, ``stress`` (macroscopic), ``time``, ``cluster_strain``, ``reference_lame``.  Also
    ``labels`` (cluster of each pixel), ``fractions`` and ``D`` is available from :meth:`interaction`."""

    def __init__(self, phase, materials, n_clusters=16, reference="regression", reference_phase=0, seed=0):
        phase = np.asarray(phase)
        if phase.ndim != 2 or phase.min() < 0 or phase.max() >= len(materials):
            raise ValueError("phase must be a 2-D array of numbers of the materials")
        if reference not in ("regression", "shear", "tangent", "fixed"):
            raise ValueError("reference must be 'regression', 'shear', 'tangent' or 'fixed'")
        self.shape, self.reference = phase.shape, reference
        self.materials = [m if hasattr(m, "update") else np.array(m, float) for m in materials]
        C = [m.C if hasattr(m, "update") else m for m in self.materials]
        present = np.unique(phase)
        want = np.broadcast_to(n_clusters, (len(materials),)).astype(int)
        if (want[present] < 1).any():
            raise ValueError("n_clusters must be at least 1")
        self.C_elastic = np.array(C)
        self._lame0 = _lame(C[reference_phase])
        flat = phase.ravel()
        features = None
        if (want[present] > 1).any():
            features = self._concentration(flat)
        labels, self.phase_of, count = np.empty(flat.size, int), [], 0
        for p in present:
            i = np.flatnonzero(flat == p)
            k = min(want[p], len(i))
            if k > 1 and np.ptp(features[i], axis=0).max() < 1e-6:              # the same everywhere: one cluster
                k = 1
            if k == 1:
                local = np.zeros(len(i), int)
            else:
                local = kmeans2(features[i], k, iter=50, minit="++", seed=seed, missing="warn")[1]
            used, local = np.unique(local, return_inverse=True)                # empty clusters are dropped
            labels[i] = count + local
            self.phase_of += [p] * len(used)
            count += len(used)
        self.labels, self.phase_of = labels.reshape(self.shape), np.array(self.phase_of)
        self.n_clusters = count
        self.fractions = np.bincount(labels, minlength=count) / flat.size
        self.groups = [(self.materials[p], np.flatnonzero(self.phase_of == p)) for p in present]
        self._D1, self._D2 = self._interaction_parts()
        self.reset()

    # ------------------------------------------------------------------------------------------ offline
    def _concentration(self, flat, tol=1e-6, max_iter=500):
        """Elastic strain at every pixel for unit macroscopic strains ``xx, yy, xy``: ``(pixels, 18)``."""
        C = self.C_elastic[flat].reshape(self.shape + (6, 6))
        lame = np.array([_lame(c) for c in self.C_elastic])
        lam0, mu0 = (lame.min(axis=0) + lame.max(axis=0)) / 2
        C0, parts = _isotropic(lam0, mu0), _green_parts(self.shape)
        f1, f2 = _factors(lam0, mu0)
        G = np.zeros((6, 6) + parts[0, 0][0].shape)
        for (a, b), (g1, g2) in parts.items():
            G[a, b] = G[b, a] = f1 * g1 + f2 * g2
        out = []
        for column in (0, 1, 3):
            E = np.zeros(6)
            E[column] = 1.0
            eps = np.tile(E, self.shape + (1,))
            for _ in range(max_iter):
                tau = np.einsum("xyab,xyb->xya", C - C0, eps)
                spec = np.fft.rfft2(tau, axes=(0, 1))
                new = E - np.fft.irfft2(np.einsum("abxy,xyb->xya", G, spec), s=self.shape, axes=(0, 1))
                change = np.linalg.norm(new - eps) / np.linalg.norm(new)
                eps = new
                if change < tol:
                    break
            else:
                raise RuntimeError("the elastic solution on the pixels did not converge")
            out.append(eps.reshape(-1, 6))
        return np.hstack(out)

    def _interaction_parts(self, block=20000):
        """``(D1, D2)``, each ``(K, K, 6, 6)``: ``D = D1 / (4 mu0) + D2 * factor2`` (Parseval: no inverse transforms)."""
        K, lab = self.n_clusters, self.labels
        spec = np.empty((K,) + (self.shape[0], self.shape[1] // 2 + 1), complex)
        for k in range(K):
            spec[k] = np.fft.rfft2(lab == k)
        spec = spec.reshape(K, -1)
        twice = np.full(self.shape[1] // 2 + 1, 2.0)                           # the real FFT keeps half the plane
        twice[0] = 1.0
        if self.shape[1] % 2 == 0:
            twice[-1] = 1.0
        weight = np.tile(twice, self.shape[0])
        npix = lab.size
        D1, D2 = np.zeros((K, K, 6, 6)), np.zeros((K, K, 6, 6))
        parts = _green_parts(self.shape)
        for start in range(0, spec.shape[1], block):
            sl = slice(start, start + block)
            re, im = spec[:, sl].real, spec[:, sl].imag
            for (a, b), pair in parts.items():
                for target, g in zip((D1, D2), pair):
                    w = g.ravel()[sl] * weight[sl]
                    if not np.any(w):
                        continue
                    value = (re * w) @ re.T + (im * w) @ im.T
                    target[:, :, a, b] += value
                    if a != b:
                        target[:, :, b, a] += value
        scale = 1.0 / (npix * npix * self.fractions[:, None, None, None])      # mean over cluster I
        return D1 * scale, D2 * scale

    def interaction(self, lam=None, mu=None):
        """``D (K, K, 6, 6)`` for a reference material (the starting one if not given)."""
        lam, mu = self._lame0 if lam is None else (lam, mu)
        f1, f2 = _factors(lam, mu)
        return f1 * self._D1 + f2 * self._D2

    # ------------------------------------------------------------------------------------------ online
    def reset(self):
        """Back to the unloaded state."""
        K = self.n_clusters
        self.state = [m.virgin(len(i)) if hasattr(m, "update") else None for m, i in self.groups]
        self.cluster_strain, self.cluster_stress = np.zeros((K, 6)), np.zeros((K, 6))
        self.strain, self.stress, self.time = np.zeros(6), np.zeros(6), 0.0
        self.reference_lame = self._lame0
        self._T = self.C_elastic[self.phase_of].copy()

    def _law(self, eps, dt):
        sig, T, new = np.empty_like(eps), np.empty((len(eps), 6, 6)), []
        for (m, i), s in zip(self.groups, self.state):
            if s is None:
                sig[i], T[i] = eps[i] @ m, m
                new.append(None)
            else:
                sig[i], T[i], t = m.update(eps[i], s, dt)
                new.append(t)
        return sig, T, new

    def _matrix(self, D, C0, T, free):
        """Jacobian in the unknowns (cluster strain increments, far-field strain increment)."""
        K = self.n_clusters
        A = D @ (T - C0)[None, :, :, :]                                          # (I, J, 6, 6)
        M = np.zeros((6 * K + 6, 6 * K + 6))
        M[:6 * K, :6 * K] = A.transpose(0, 2, 1, 3).reshape(6 * K, 6 * K)
        M[:6 * K, :6 * K][np.diag_indices(6 * K)] += 1.0
        M[:6 * K, 6 * K:] = -np.tile(np.eye(6), (K, 1))
        for c in range(6):
            if free[c]:                                                          # stress prescribed
                M[6 * K + c, :6 * K] = (self.fractions[:, None] * T[:, c, :]).ravel()
            else:
                M[6 * K + c, c:6 * K:6] = self.fractions
        return M

    def _increment(self, dt, lame, goal_strain, goal_stress, free, guess, tol, max_iter):
        """Newton iterations for one increment with the reference ``lame``; None if they fail."""
        K, D, C0 = self.n_clusters, self.interaction(*lame), _isotropic(*lame)
        de, de0 = guess[0].copy(), guess[1].copy()
        for _ in range(max_iter):
            eps = self.cluster_strain + de
            sig, T, new = self._law(eps, dt)
            ds = sig - self.cluster_stress
            r = de + np.einsum("ijab,jb->ia", D, ds - de @ C0, optimize=True) - de0
            total_e, total_s = self.fractions @ eps, self.fractions @ sig
            rc = np.where(free, total_s - goal_stress, total_e - goal_strain)
            size_s = np.linalg.norm(self.fractions @ np.abs(sig)) + np.linalg.norm(goal_stress) + 1e-300
            size_e = max(np.linalg.norm(eps), np.linalg.norm(goal_strain), 1e-8)   # the goal may be exactly zero
            if not (np.isfinite(r).all() and np.isfinite(rc).all()):
                return None
            if (np.linalg.norm(r) <= tol * size_e and np.linalg.norm(rc[free]) <= tol * size_s
                    and np.linalg.norm(rc[~free]) <= tol * size_e):
                return de, de0, sig, T, new
            x = np.linalg.solve(self._matrix(D, C0, T, free), -np.r_[r.ravel(), rc])
            de += x[:6 * K].reshape(K, 6)
            de0 += x[6 * K:]
        return None

    def _tangent_from(self, T, lame):
        """Macroscopic tangent of the clustered model for the cluster tangents ``T``."""
        K = self.n_clusters
        M = self._matrix(self.interaction(*lame), _isotropic(*lame), T, np.zeros(6, bool))
        rhs = np.zeros((6 * K + 6, 6))
        rhs[6 * K:] = np.eye(6)
        x = np.linalg.solve(M, rhs)[:6 * K].reshape(K, 6, 6)
        return np.einsum("i,iab,ibc->ac", self.fractions, T, x)

    def _fit_reference(self, de_macro, ds_macro, T, lame):
        """A new reference material, or the old one if the data do not fix a valid one."""
        if self.reference == "tangent":
            lam, mu = _lame(self._tangent_from(T, lame))
        else:
            # Least squares fit of ds = lam tr(de) I + 2 mu de.  The volume and deviatoric parts are orthogonal, so each constant
            # follows from its own part and a tiny volume change cannot spoil the shear modulus.
            strain = de_macro * np.array([1, 1, 1, 0.5, 0.5, 0.5])
            weight = np.array([1.0, 1, 1, 2, 2, 2])
            volume = _M @ de_macro
            dev, dev_stress = strain - _M * volume / 3, ds_macro - _M * (_M @ ds_macro) / 3
            norm = float(weight @ (dev * dev))
            if norm == 0:
                return lame
            mu = float(weight @ (dev_stress * dev)) / (2 * norm)
            if self.reference == "regression" and abs(volume) > 0.01 * np.sqrt(norm):
                lam = float(_M @ ds_macro) / (3 * volume) - 2 * mu / 3
            else:                                                                # keep the Poisson ratio
                lam = lame[0] * mu / lame[1]
        if not (np.isfinite(lam) and np.isfinite(mu) and mu > 0 and 3 * lam + 2 * mu > 0):
            return lame
        return float(lam), float(mu)

    def step(self, dt, strain=None, stress=None, tol=1e-8, max_iter=30, cutbacks=8, reference_tol=1e-3):
        """Advance by ``dt``.  Per component give the macroscopic ``strain`` or, where ``strain`` is ``nan``, the ``stress``
        (0 by default).  Returns ``(strain, stress)``."""
        if dt < 0:
            raise ValueError("the time step must not be negative")
        E1 = np.full(6, np.nan) if strain is None else np.array(strain, float)
        free = np.isnan(E1)
        S1 = np.zeros(6) if stress is None else np.asarray(stress, float)
        E0, S0, done, part, cuts = self.strain, self.stress, 0.0, 1.0, 0
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            goal_e = np.where(free, 0.0, E0 + a * (np.where(free, 0.0, E1) - E0))
            goal_s = np.where(free, S0 + a * (S1 - S0), 0.0)
            lame, result = self.reference_lame, None
            guess = np.zeros((self.n_clusters, 6)), np.zeros(6)
            try:
                for it in range(1 if self.reference == "fixed" else 20):
                    result = self._increment((a - done) * dt, lame, goal_e, goal_s, free, guess, tol, max_iter)
                    if result is None:
                        break
                    de, de0, sig, T, new = result
                    if self.reference == "fixed":
                        break
                    guess = de, de0
                    fitted = self._fit_reference(self.fractions @ de, self.fractions @ (sig - self.cluster_stress), T, lame)
                    change = max(abs(f - o) for f, o in zip(fitted, lame)) / abs(lame[1] + fitted[1])
                    if change <= reference_tol:
                        break
                    lame = tuple(0.5 * (np.array(lame) + np.array(fitted))) if it > 8 else fitted   # damped if slow
            except (np.linalg.LinAlgError, FloatingPointError):
                result = None
            if result is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("the clustered cell did not converge after time %g" % self.time)
                continue
            self.cluster_strain, self.cluster_stress = self.cluster_strain + de, sig
            self.state, self._T, self.reference_lame = new, T, lame
            self.strain, self.stress = self.fractions @ self.cluster_strain, self.fractions @ sig
            self.time, done = self.time + (a - done) * dt, a
        return self.strain, self.stress

    def run(self, times, strain=None, stress=None, **options):
        """Step through ``times``; returns the histories ``(strain, stress)``, one row per time."""
        def at(v, t):
            return v(t) if callable(v) else v
        out = [tuple(v.copy() for v in self.step(max(t - self.time, 0.0), at(strain, t), at(stress, t), **options)) for t in times]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def tangent(self):
        """Macroscopic tangent ``d stress / d strain`` (6x6) of the last step."""
        return self._tangent_from(self._T, self.reference_lame)
