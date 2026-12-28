class MovingWheels:
    """Forces P that run along a beam; `x0` are their places at time 0."""
    def __init__(self, x_nodes, P, speed, x0):
        self.x, self.P, self.v, self.x0 = x_nodes, P, speed, np.atleast_1d(x0)

    def force_at(self, t, n_dof, npn):
        F = np.zeros(n_dof)
        for x in self.x0 + self.v * t:
            e = min(np.searchsorted(self.x, x, side="right") - 1, len(self.x) - 2)
            L = self.x[e + 1] - self.x[e]
            F[npn * e:npn * e + 4] -= self.P * hermite((x - self.x[e]) / L, L)
        return F
