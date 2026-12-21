# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
history_recovery.py -- recovery of element history variables left out of a hyper-reduced mesh (item 158).

Hyper-reduction evaluates only the selected elements, so the history variables (damage, plastic strain, the largest
opening reached) of the left-out elements are not advanced. Three policies bring them back:

  * ``GappyRecovery(U, indices)``: gappy-POD reconstruction of the whole history vector from its values at the
    selected elements; the pseudo-inverse of ``U[indices]`` is computed once and cached. Costs ``n m + m k`` per
    recovery (n history values, m modes, k selected), which is expensive for an explicit analysis;
  * ``CatchUpRecovery(update_fn, left_out, rate)``: the left-out elements are updated from the current state only every
    ``rate`` increments (a mixed-time update at a lower rate), costing ``len(left_out) / rate`` element updates per
    increment. For monotone histories the error is the part of the peak missed between updates;
  * ``RefreshRecovery(interval)``: the exact history is taken from a full-order increment every ``interval`` increments.

Each policy reports its cost (``cost(n_steps)``) and ``recovery_error`` gives the relative error against a full-order
run.

References (methods in this module are adopted from):
  - J. Selvaraj, S. R. Hallett (2024), history-variable recovery for the left-out elements (catch-up at a lower rate)
  - D. Ryckelynck (2009), "Hyper-reduction of mechanical models involving internal variables", Int. J. Numer. Methods
    Eng. 77:75-89
  - R. Everson, L. Sirovich (1995), "Karhunen-Loeve procedure for gappy data", J. Opt. Soc. Am. A 12:1657-1664
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

__all__ = ["GappyRecovery", "CatchUpRecovery", "RefreshRecovery", "recovery_error"]


def recovery_error(recovered, reference):
    """Relative 2-norm error of a recovered history vector against the full-order one."""
    ref = np.asarray(reference, float)
    return float(np.linalg.norm(np.asarray(recovered, float) - ref) / max(np.linalg.norm(ref), 1e-300))


class GappyRecovery:
    name = "gappy"

    def __init__(self, U, indices):
        self.U = np.asarray(U, float)
        self.indices = np.asarray(indices, int)
        if len(self.indices) < self.U.shape[1]:
            raise ValueError("GappyRecovery: need at least as many selected elements as modes")
        self._P = np.linalg.pinv(self.U[self.indices, :])     # cached projector (m x k)

    def recover(self, values_at_indices):
        return self.U @ (self._P @ np.asarray(values_at_indices, float))

    def cost(self, n_steps, recoveries_per_step=1.0):
        n, m = self.U.shape
        k = len(self.indices)
        per = n * m + m * k
        return {"policy": self.name, "per_recovery_ops": per, "total_ops": per * recoveries_per_step * n_steps}


class CatchUpRecovery:
    name = "catch-up"

    def __init__(self, update_fn, left_out, rate):
        if rate < 1:
            raise ValueError("CatchUpRecovery: rate must be at least 1")
        self.update_fn = update_fn
        self.left_out = np.asarray(left_out, int)
        self.rate = int(rate)

    def step(self, k, u, history):
        """Call once per increment ``k`` with the current state ``u`` and the history vector (modified in place and
        returned): every ``rate``-th increment ``history[left_out] = update_fn(left_out, u, history)``."""
        if k % self.rate == 0:
            history[self.left_out] = self.update_fn(self.left_out, u, history)
        return history

    def cost(self, n_steps):
        per = len(self.left_out) / self.rate
        return {"policy": self.name, "element_updates_per_step": per, "total_element_updates": per * n_steps}


class RefreshRecovery:
    name = "refresh"

    def __init__(self, interval):
        if interval < 1:
            raise ValueError("RefreshRecovery: interval must be at least 1")
        self.interval = int(interval)

    def needs_full_step(self, k):
        """True at the increments where the full-order mesh must be evaluated."""
        return k % self.interval == 0

    def cost(self, n_steps, n_elements=None, n_selected=None):
        full_steps = n_steps // self.interval + (1 if n_steps % self.interval else 0)
        out = {"policy": self.name, "full_order_increments": full_steps}
        if n_elements is not None and n_selected is not None:
            out["extra_element_evaluations"] = full_steps * (n_elements - n_selected)
        return out
