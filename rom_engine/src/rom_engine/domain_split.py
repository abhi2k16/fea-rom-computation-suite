# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
domain_split.py -- split the elements of a mesh into a reduced domain and a full-order domain (item 154).

The reduced domain is advanced with a reduced model (see ``explicit_reduced_dynamics``); the full-order domain, which
contains the region of interest (a crack path, a contact zone) and the elements with boundary conditions or loads, is
advanced exactly. Nodes shared by both domains (the interface) belong to the FULL-ORDER side, so they supply the
reduced domain with exact boundary values. With a lumped mass the two sides are advanced separately and coupled by
the order of operations: no coupling matrix is needed.

``split_elements`` chooses the reduced domain by a predicate / mask, or by a score and a target ratio
(``target_ratio`` = fraction of elements in the reduced domain; the lowest-scoring elements are reduced), and can
force elements touching given DOFs to stay full-order.

References (methods in this module are adopted from):
  - J. Selvaraj, S. R. Hallett (2024), explicit adaptive reduced-order modelling of delamination with cohesive
    elements (domain split, interface nodes on the full-order side)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass
import numpy as np

__all__ = ["DomainSplit", "split_elements"]


@dataclass
class DomainSplit:
    """Result of ``split_elements``. DOF arrays are sorted global DOF numbers."""
    reduced_elements: np.ndarray
    full_elements: np.ndarray
    reduced_dofs: np.ndarray      # DOFs touched only by reduced-domain elements (and not forced full)
    full_dofs: np.ndarray         # DOFs touched by at least one full-order element (includes the interface)
    interface_dofs: np.ndarray    # DOFs touched by both domains

    @property
    def ratio(self):
        """Fraction of the elements that are in the reduced domain."""
        n = len(self.reduced_elements) + len(self.full_elements)
        return len(self.reduced_elements) / n if n else 0.0


def split_elements(elem_dofs, *, reduced=None, score=None, target_ratio=None, keep_full_dofs=None,
                   keep_full_elements=None):
    """Split elements into reduced and full-order domains.

    Exactly one of ``reduced`` (boolean mask of length n_elem, or ``callable(e) -> bool``) and ``score`` +
    ``target_ratio`` must be given. ``keep_full_dofs`` / ``keep_full_elements`` force elements touching those DOFs,
    or those elements, to the full-order domain (supports, loaded nodes, cohesive layers). Returns a ``DomainSplit``."""
    n_elem = len(elem_dofs)
    if (reduced is None) == (score is None):
        raise ValueError("split_elements: give either `reduced` or `score` with `target_ratio`")
    if score is not None:
        if target_ratio is None or not 0.0 <= target_ratio <= 1.0:
            raise ValueError("split_elements: target_ratio must be in [0, 1] when `score` is given")
        score = np.asarray(score, float)
        if score.shape != (n_elem,):
            raise ValueError("split_elements: score must have one entry per element")
        n_red = int(round(target_ratio * n_elem))
        mask = np.zeros(n_elem, bool)
        mask[np.argsort(score, kind="stable")[:n_red]] = True
    elif callable(reduced):
        mask = np.array([bool(reduced(e)) for e in range(n_elem)])
    else:
        mask = np.asarray(reduced, bool).copy()
        if mask.shape != (n_elem,):
            raise ValueError("split_elements: mask must have one entry per element")
    if keep_full_elements is not None:
        mask[np.asarray(keep_full_elements, int)] = False
    if keep_full_dofs is not None:
        kf = set(int(d) for d in np.asarray(keep_full_dofs).ravel())
        for e in range(n_elem):
            if mask[e] and kf.intersection(int(d) for d in elem_dofs[e]):
                mask[e] = False
    red_e, full_e = np.flatnonzero(mask), np.flatnonzero(~mask)
    dofs_red = set(int(d) for e in red_e for d in elem_dofs[e])
    dofs_full = set(int(d) for e in full_e for d in elem_dofs[e])
    inter = dofs_red & dofs_full
    return DomainSplit(red_e, full_e, np.array(sorted(dofs_red - dofs_full), int),
                       np.array(sorted(dofs_full), int), np.array(sorted(inter), int))
