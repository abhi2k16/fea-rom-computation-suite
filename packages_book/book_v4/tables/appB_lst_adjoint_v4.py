import numpy as np
from fea_engine import elements as elmod
from fea_engine import differentiable as df
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem

# two bars, loaded at the top
nodes = np.array([[-1.0, 0.0], [0.0, 0.6], [1.0, 0.0]])
system = FESystem(Mesh(nodes, np.array([[0, 1], [1, 2]]), dim=2), elmod.TrussTL2D())
system.fix_dofs([0, 2], [0, 1]); system.add_nodal_force([1], 1, -2.0e6)
bars = (210e9, 2e-4)                             # E, A

class Spring(df.AdditiveCorrection):             # at the top, stiffness theta
    def __init__(self, theta): self.theta = theta
    def value(self, u): return self.theta * u
    def jacobian(self, u): return self.theta * np.eye(2)

def solve(theta):
    F = system.F.copy()
    _, u, K, _, ok, _ = df._newton_equilibrium(system, bars, Spring(theta), F, tol=1e-12)
    assert ok; return u, K

theta = 5.0e6; u, K = solve(theta)               # wanted: derivative of u[1]
g = df.adjoint_gradient(K, np.array([0.0, 1.0]), lambda lam: lam @ u)
h = 1e-4 * theta
print("deflection (mm): ", round(1e3 * u[1], 4))
print("adjoint:         ", f"{g:.8e}")
two = solve(theta + h)[0][1] - solve(theta - h)[0][1]
print("difference:      ", f"{two / (2 * h):.8e}")
