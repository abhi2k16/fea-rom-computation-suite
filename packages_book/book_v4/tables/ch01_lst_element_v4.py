from fea_engine.elements import Element, ELEMENT_REGISTRY, gauss_legendre

def hermite(s, L):
    """The four functions of a beam element at s = 0..1."""
    return np.array([1 - 3*s**2 + 2*s**3, L * (s - 2*s**2 + s**3),
                     3*s**2 - 2*s**3, L * (s**3 - s**2)])

class Bed(Element):
    """Supports a beam element from below."""
    n_nodes, dofs_per_node, dim, gauss_order = 2, 2, 1, 4
    dof_names = ("uy", "rz")

    def _sum(self, X, term):             # integral over the length
        L = X[1, 0] - X[0, 0]; s, w = gauss_legendre(self.gauss_order)
        return sum(term(hermite((1 + si) / 2, L)) * wi * L / 2 for si, wi in zip(s, w))

    def internal_force(self, X, u, mat, **kw):
        return self._sum(X, lambda H: -mat.response(H @ u)[0] * H)

    def tangent_stiffness(self, X, u, mat, **kw):
        return self._sum(X, lambda H: mat.response(H @ u)[1] * np.outer(H, H))

    def stiffness(self, X, mat, **kw):   # linear solvers: contact everywhere
        return self._sum(X, lambda H: mat.k * np.outer(H, H))

    def mass(self, X, rho, **kw):
        return np.zeros((4, 4))

ELEMENT_REGISTRY["bed"] = Bed
