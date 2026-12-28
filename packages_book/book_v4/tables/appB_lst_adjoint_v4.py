import numpy as np
from fea_engine import elements as elmod
from fea_engine.differentiable import AdditiveCorrection, _newton_equilibrium, adjoint_gradient
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem

nodes = np.array([[-1.0, 0.0], [0.0, 0.6], [1.0, 0.0]])          # two bars, loaded at the top
system = FESystem(Mesh(nodes, np.array([[0, 1], [1, 2]]), dim=2), elmod.TrussTL2D())
system.fix_dofs([0, 2], [0, 1]); system.add_nodal_force([1], 1, -2.0e6)
bars = (210e9, 2e-4)                                             # E, A

class Spring(AdditiveCorrection):                                # a spring at the top, stiffness theta
    def __init__(self, theta): self.theta = theta
    def value(self, u): return self.theta * u
    def jacobian(self, u): return self.theta * np.eye(2)

def solve(theta):
    _, u, K, _, ok, _ = _newton_equilibrium(system, bars, Spring(theta), system.F.copy(), tol=1e-12)
    assert ok; return u, K

theta = 5.0e6; u, K = solve(theta)                               # wanted: derivative of the deflection u[1]
g = adjoint_gradient(K, np.array([0.0, 1.0]), lambda lam: lam @ u)
h = 1e-4 * theta
print("deflection (mm): ", round(1e3 * u[1], 4))
print("adjoint:         ", f"{g:.8e}")
print("difference:      ", f"{(solve(theta + h)[0][1] - solve(theta - h)[0][1]) / (2 * h):.8e}")
