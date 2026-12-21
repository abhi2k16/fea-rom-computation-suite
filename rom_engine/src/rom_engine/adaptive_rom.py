# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
adaptive_rom.py -- training-free adaptive POD-ECSW controller for time-stepping problems (item 156).

No offline stage: the controller runs full-order increments, collects snapshots, builds a POD basis and ECSW weights
from them, switches to reduced steps, and refreshes the model when a policy says so. The three problem-specific pieces
are callbacks, so the controller is independent of the solver:

    full_step(state)      -> state          one full-order increment
    snapshot_fn(state)    -> (n,) vector    what is recorded for POD / ECSW (e.g. the displacement)
    builder(snapshots)    -> reduced_step   builds the reduced model from (n, k) snapshots and returns a callable
                                            reduced_step(state) -> state (``pod_ecsw_builder`` does POD + ECSW)

Control parameters (all explicit, all logged): ``train_steps`` (full-order increments before the first reduced step),
``snapshot_interval``, ``refresh_steps`` (full-order increments run at each refresh to collect new snapshots),
``window`` (number of newest snapshots used for a rebuild; None = all), ``policy`` (when to refresh) and ``xi`` (the
participation level: with xi in [0, 1) one increment in every ``round(1 / (1 - xi))`` is a full-order one and its
snapshot is recorded; xi = 0 means every increment is full-order, so use xi = None for none).

Refresh policies: ``FixedInterval(n_upd)`` (the update interval of the source), ``IndicatorPolicy(fn, threshold)``
(refresh when ``fn(state)`` exceeds the threshold, e.g. a residual or energy indicator) and ``CallablePolicy(fn)``.

References (methods in this module are adopted from):
  - J. Selvaraj, S. R. Hallett (2024), training-free adaptive POD-ECSW for explicit delamination analysis
  - B. Peherstorfer, K. Willcox (2015), "Online adaptive model reduction for nonlinear systems via low-rank updates"
  - T. Chapman, P. Avery, P. Collins, C. Farhat (2017), "Accelerated mesh sampling for the hyper reduction of
    nonlinear computational models", Int. J. Numer. Methods Eng. 109:1623-1654
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

__all__ = ["RefreshPolicy", "FixedInterval", "IndicatorPolicy", "CallablePolicy", "AdaptiveROMController",
           "pod_ecsw_builder"]


class RefreshPolicy:
    def should_refresh(self, step, since_refresh, state):
        raise NotImplementedError


class FixedInterval(RefreshPolicy):
    """Refresh every ``n_upd`` reduced increments."""

    def __init__(self, n_upd):
        if n_upd < 1:
            raise ValueError("FixedInterval: n_upd must be at least 1")
        self.n_upd = int(n_upd)

    def should_refresh(self, step, since_refresh, state):
        return since_refresh >= self.n_upd


class IndicatorPolicy(RefreshPolicy):
    """Refresh when ``fn(state) > threshold`` (at least ``min_gap`` reduced increments after the last refresh)."""

    def __init__(self, fn, threshold, min_gap=1):
        self.fn, self.threshold, self.min_gap = fn, float(threshold), int(min_gap)

    def should_refresh(self, step, since_refresh, state):
        return since_refresh >= self.min_gap and float(self.fn(state)) > self.threshold


class CallablePolicy(RefreshPolicy):
    """Refresh when ``fn(step, since_refresh, state)`` is true."""

    def __init__(self, fn):
        self.fn = fn

    def should_refresh(self, step, since_refresh, state):
        return bool(self.fn(step, since_refresh, state))


class AdaptiveROMController:
    def __init__(self, full_step, snapshot_fn, builder, *, train_steps, snapshot_interval=1, refresh_steps=None,
                 window=None, policy=None, xi=None):
        if train_steps < 1 or snapshot_interval < 1:
            raise ValueError("AdaptiveROMController: train_steps and snapshot_interval must be at least 1")
        if xi is not None and not 0.0 <= xi < 1.0:
            raise ValueError("AdaptiveROMController: xi must be in [0, 1) or None")
        self.full_step, self.snapshot_fn, self.builder = full_step, snapshot_fn, builder
        self.train_steps = int(train_steps)
        self.snapshot_interval = int(snapshot_interval)
        self.refresh_steps = int(refresh_steps if refresh_steps is not None else train_steps)
        self.window = window
        self.policy = policy
        self.xi = xi
        self.full_every = None if xi is None else max(1, int(round(1.0 / (1.0 - xi))))
        self.snapshots = []
        self.log = []
        self.n_full = 0
        self.n_reduced = 0
        self.n_builds = 0
        self._reduced = None
        self.parameters = dict(train_steps=self.train_steps, snapshot_interval=self.snapshot_interval,
                               refresh_steps=self.refresh_steps, window=window, xi=xi,
                               policy=type(policy).__name__ if policy is not None else None)

    def _full(self, state, step, record=True):
        state = self.full_step(state)
        self.n_full += 1
        if record and step % self.snapshot_interval == 0:
            self.snapshots.append(np.asarray(self.snapshot_fn(state), float).copy())
        return state

    def _build(self, step, reason):
        S = self.snapshots if self.window is None else self.snapshots[-int(self.window):]
        self._reduced = self.builder(np.column_stack(S))
        self.n_builds += 1
        self.log.append({"step": step, "event": "build", "reason": reason, "n_snapshots": len(S)})

    def run(self, state, n_steps):
        """Advance ``state`` by ``n_steps`` increments. Returns the final state; ``self.log`` holds the events and
        ``self.n_full`` / ``self.n_reduced`` the increment counts (cost accounting)."""
        since_refresh = 0
        k_reduced = 0
        step = 0
        while step < n_steps:
            if self._reduced is None:
                want = min(self.train_steps if self.n_builds == 0 else self.refresh_steps, n_steps - step)
                for _ in range(want):
                    state = self._full(state, step)
                    step += 1
                self.log.append({"step": step, "event": "full-order training", "increments": want})
                if len(self.snapshots) >= 2:
                    self._build(step, "initial" if self.n_builds == 0 else "refresh")
                since_refresh = 0
                continue
            if self.full_every is not None and (k_reduced + 1) % self.full_every == 0:
                state = self._full(state, step)
            else:
                state = self._reduced(state)
                self.n_reduced += 1
            k_reduced += 1
            since_refresh += 1
            step += 1
            if self.policy is not None and self.policy.should_refresh(step, since_refresh, state):
                self.log.append({"step": step, "event": "refresh requested"})
                self._reduced = None
        return state


def pod_ecsw_builder(elem_dofs, elem_force_fn, make_step, *, energy_threshold=0.999, max_modes=None, tol=1e-6,
                     elem_tangent_fn=None, **selection):
    """Builder for ``AdaptiveROMController``: POD basis of the snapshots (``PodBasis``, retaining ``energy_threshold``
    of the energy or ``max_modes`` modes), ECSW weights from the same snapshots (``ECSW.fit``; ``tol`` and any
    ``selection`` options of ``ecsw_weights``), then ``make_step(V, ecsw, info)`` returns the reduced step callable
    (``info`` has ``n_modes`` and ``n_elements``)."""
    from .pod import PodBasis
    from .hyper_reduction import ECSW

    def builder(snapshots):
        pod = PodBasis()
        pod.fit(snapshots, n_modes=max_modes, energy_threshold=None if max_modes else energy_threshold)
        V = pod.V
        ecsw = ECSW.fit(V, snapshots, elem_dofs, elem_force_fn, elem_tangent_fn, tol=tol, **selection)
        return make_step(V, ecsw, {"n_modes": V.shape[1], "n_elements": ecsw.n_selected})
    return builder
