# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_partitioned_pod.py -- validates rom_engine.pod.PartitionedPodBasis (Oliver et al. 2017, Section 3.2.2) on
snapshot matrices built with a known structure: two row domains, an "elastic" regime of rank 2 per domain and an
"inelastic" regime that repeats the elastic directions and adds two new ones per domain.

  1. The combined basis is orthonormal, block-diagonal over the domains, has the expected 2 + 2 modes per domain, and
     reproduces every snapshot; the inelastic block is orthogonal to the elastic block of the same domain.
  2. A regime already spanned by an earlier one contributes no mode.
  3. One domain and one regime give the same subspace as PodBasis; with weights, the basis is W-orthonormal and spans
     the same subspace as mass-weighted PodBasis with M = diag(w).
  4. Per-block truncation lookup order, per-domain / per-regime errors, use as a GalerkinROM basis, and refusals.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from rom_engine import GalerkinROM, PartitionedPodBasis, PodBasis

RNG = np.random.default_rng(7)
N_REG, N_COH = 30, 12
N = N_REG + N_COH
REG = np.arange(N_REG)
COH = np.arange(N_REG, N)


def _orth(n, k):
    return np.linalg.qr(RNG.standard_normal((n, k)))[0]


def _structured(n_e=20, n_i=25):
    """Elastic columns: rank 2 per domain. Inelastic: elastic span plus 2 new directions per domain."""
    Er, Ec = _orth(N_REG, 4), _orth(N_COH, 4)
    X = np.zeros((N, n_e + n_i))
    X[REG, :n_e] = Er[:, :2] @ RNG.standard_normal((2, n_e))
    X[COH, :n_e] = Ec[:, :2] @ RNG.standard_normal((2, n_e))
    X[REG, n_e:] = Er @ RNG.standard_normal((4, n_i))
    X[COH, n_e:] = Ec @ RNG.standard_normal((4, n_i))
    regimes = {"elastic": np.arange(n_e), "inelastic": np.arange(n_e, n_e + n_i)}
    return X, regimes


def _projector(V, w=None):
    w = np.ones(V.shape[0]) if w is None else w
    G = V.T @ (w[:, None] * V)
    return V @ np.linalg.solve(G, V.T * w)


def test_structure_orthonormality_and_reproduction():
    X, regimes = _structured()
    pb = PartitionedPodBasis().fit(X, domains={"reg": REG, "coh": COH}, regimes=regimes,
                                   energy_threshold=1 - 1e-12)
    assert pb.orthonormality_error() < 1e-12
    for d in ("reg", "coh"):
        for r in ("elastic", "inelastic"):
            assert pb.blocks[(d, r)]["n_modes"] == 2
    assert pb.n_modes == 8
    assert np.all(pb.block("reg", "elastic")[COH] == 0) and np.all(pb.block("coh", "inelastic")[REG] == 0)
    assert np.max(np.abs(pb.block("reg", "elastic").T @ pb.block("reg", "inelastic"))) < 1e-12
    assert pb.reconstruction_error(X) < 1e-12
    # column order follows Eq. 47: elastic blocks first, then inelastic
    assert [k for k in pb.slices] == [("reg", "elastic"), ("coh", "elastic"), ("reg", "inelastic"),
                                      ("coh", "inelastic")]
    assert "partitioned POD: 8 modes" in pb.summary()


def test_regime_already_spanned_adds_no_mode():
    X, regimes = _structured()
    X2 = np.hstack([X, X[:, regimes["elastic"]] @ RNG.standard_normal((len(regimes["elastic"]), 6))])
    regimes["repeat"] = np.arange(X.shape[1], X2.shape[1])
    pb = PartitionedPodBasis().fit(X2, domains={"reg": REG, "coh": COH}, regimes=regimes,
                                   energy_threshold=1 - 1e-12)
    assert pb.blocks[("reg", "repeat")]["n_modes"] == 0
    assert pb.blocks[("coh", "repeat")]["projected_fraction"] < 1e-12
    assert pb.n_modes == 8


def test_single_partition_matches_pod_and_weights():
    X = RNG.standard_normal((N, 15)) @ np.diag(np.logspace(0, -6, 15)) @ RNG.standard_normal((15, 40))
    pb = PartitionedPodBasis().fit(X, n_modes=5)
    ref = PodBasis().fit(X, n_modes=5)
    assert np.allclose(_projector(pb.V), _projector(ref.V), atol=1e-10)
    w = RNG.uniform(0.5, 2.0, N)
    pbw = PartitionedPodBasis().fit(X, n_modes=5, weights=w)
    refw = PodBasis().fit(X, n_modes=5, M=np.diag(w))
    assert pbw.orthonormality_error() < 1e-12
    assert np.allclose(_projector(pbw.V, w), _projector(refw.V, w), atol=1e-9)
    q = pbw.project(X[:, 0])
    assert np.allclose(q, pbw.V.T @ (w * X[:, 0]))                           # V^T W x
    assert np.allclose(pbw.expand(q), _projector(pbw.V, w) @ X[:, 0])
    assert pbw.project(X).shape == (5, 40)


def test_truncation_lookup_order():
    X, regimes = _structured()
    pb = PartitionedPodBasis().fit(X, domains={"reg": REG, "coh": COH}, regimes=regimes,
                                   n_modes={("reg", "elastic"): 1, "coh": 2, "default": 1})
    assert pb.blocks[("reg", "elastic")]["n_modes"] == 1          # (domain, regime) key
    assert pb.blocks[("coh", "elastic")]["n_modes"] == 2          # domain key
    assert pb.blocks[("coh", "inelastic")]["n_modes"] == 2
    assert pb.blocks[("reg", "inelastic")]["n_modes"] == 1        # default


def test_errors_by_block_and_galerkin_basis():
    X, regimes = _structured()
    pb = PartitionedPodBasis().fit(X, domains={"reg": REG, "coh": COH}, regimes=regimes,
                                   n_modes={"elastic": 2, "inelastic": 1})
    by_d = pb.reconstruction_error(X, by="domain")
    by_r = pb.reconstruction_error(X, by="regime")
    assert set(by_d) == {"reg", "coh"} and set(by_r) == {"elastic", "inelastic"}
    assert by_r["elastic"] < 1e-12 < by_r["inelastic"]
    rom = GalerkinROM(pb)
    assert rom.V.shape == (N, pb.n_modes)


def test_refusals():
    X, regimes = _structured()
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(X, domains={"a": REG, "b": REG}, n_modes=2)            # overlap
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(X, domains={"a": REG}, n_modes=2)                      # rows not covered
    PartitionedPodBasis().fit(X, domains={"a": REG}, n_modes=2, cover_rows=False)
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(X, n_modes=2, weights=-np.ones(N))
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(X, domains={"reg": REG, "coh": COH}, n_modes={"reg": 2})  # no rule for coh
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(np.zeros((N, 5)), n_modes=2)                           # nothing kept
    with pytest.raises(ValueError):
        PartitionedPodBasis().fit(X, n_modes=2).reconstruction_error(X, by="row")
