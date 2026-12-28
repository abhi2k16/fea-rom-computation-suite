from fea_engine.elements import Element, ELEMENT_REGISTRY, gauss_legendre

class Bed(Element):
    """Supports a beam element from below; the material says how it answers a deflection."""
    n_nodes, dofs_per_node, dim, gauss_order = 2, 2, 1, 4
    dof_names = ("uy", "rz")

    def _sum(self, X, term):                                 # integral over the length of the element
        L = X[1, 0] - X[0, 0]; s, w = gauss_legendre(self.gauss_order)
        return sum(term(hermite((1 + si) / 2, L)) * wi * L / 2 for si, wi in zip(s, w))

    def internal_force(self, X, u, mat, **kw):
        return self._sum(X, lambda H: -mat.response(H @ u)[0] * H)

    def tangent_stiffness(self, X, u, mat, **kw):
        return self._sum(X, lambda H: mat.response(H @ u)[1] * np.outer(H, H))

    def stiffness(self, X, mat, **kw):                       # linear solvers: contact everywhere
        return self._sum(X, lambda H: mat.k * np.outer(H, H))

    def mass(self, X, rho, **kw):
        return np.zeros((4, 4))

ELEMENT_REGISTRY["bed"] = Bed
