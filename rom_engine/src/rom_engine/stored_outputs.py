# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
stored_outputs.py -- stresses, reactions and other linear results of a reduced model without returning to the full mesh.

A reduced displacement is u = V q.  Every result that is linear in u, such as a stress at a point or a reaction, is then linear in q:

    y(mu) = sum_q theta_q(mu) Y_q u = sum_q theta_q(mu) (Y_q V) q

The products Y_q V are computed once.  Afterwards a query costs one small matrix-vector product per term, however expensive the
recovery of the full model is.  Nonlinear results such as the von Mises stress follow from the stored components.

    stress = StoredOutputs(V, [lambda u: stress_of_part_1(u), lambda u: stress_of_part_2(u)], theta_func)
    s = stress(mu, q)                    # same shape as the full recovery returns
    peak = von_mises_plane_stress(s).max()

References (methods in this module are adopted from)
----------------------------------------------------
- G. Rozza, D. B. P. Huynh, A. T. Patera (2008), Reduced basis approximation and a posteriori error estimation for affinely
  parametrized elliptic coercive partial differential equations, Arch. Comput. Methods Eng. 15(3), 229-275 (offline-online outputs).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.sparse as sp


class StoredOutputs:
    """Outputs that are linear in the displacement, stored for the vectors of a basis.

    Parameters
    ----------
    basis : (n, r) array or fitted PodBasis
    maps : list
        One entry per term: a matrix (dense or sparse, p x n) or a function of a displacement vector (n,) that returns an array of
        any shape.  The function must be linear; this is checked on a combination of the basis vectors.
    theta_func : callable, optional
        theta_func(mu) returns one factor per term.  Without it all factors are one.
    """

    def __init__(self, basis, maps, theta_func=None):
        V = np.asarray(getattr(basis, "V", basis))
        self.theta_func, self.shape, self.terms = theta_func, None, []
        w = np.linspace(1.0, -0.5, V.shape[1])
        for A in maps:
            if callable(A):
                cols = [np.asarray(A(v)) for v in V.T]
                shape, Y = cols[0].shape, np.column_stack([c.ravel() for c in cols])
                y = np.ravel(A(V @ w))
                if np.linalg.norm(Y @ w - y) > 1e-8 * max(np.linalg.norm(y), np.linalg.norm(Y)):
                    raise ValueError("an output is not linear in the displacement; store its linear components instead")
            else:
                Y = A @ V if sp.issparse(A) else np.asarray(A) @ V
                Y = Y.reshape(-1, V.shape[1])
                shape = (len(Y),)
            if self.shape not in (None, shape):
                raise ValueError("all terms must return the same shape")
            self.shape = shape
            self.terms.append(Y)
        self._all = np.hstack(self.terms)

    def __call__(self, mu, q):
        """The outputs for parameters ``mu`` and reduced coefficients ``q``."""
        theta = np.ones(len(self.terms)) if self.theta_func is None else np.ravel(self.theta_func(mu))
        if len(theta) != len(self.terms):
            raise ValueError("theta_func must return one factor per term")
        return (self._all @ np.concatenate([t * np.asarray(q) for t in theta])).reshape(self.shape)


def von_mises_plane_stress(s):
    """Von Mises stress from components (..., 3) = (xx, yy, xy) in plane stress."""
    s = np.asarray(s)
    return np.sqrt(s[..., 0] ** 2 - s[..., 0] * s[..., 1] + s[..., 1] ** 2 + 3 * s[..., 2] ** 2)
