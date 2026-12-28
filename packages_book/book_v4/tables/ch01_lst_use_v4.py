from ch01_rail import EI, K_BED, WHEEL, Ballast, Bed, MovingWheels, model, pass_over, weight
from fea_engine import nonlinear_solver as nls

system, mat, rho, x = model()            # rail, bed and settled bed on the same nodes
wheels = MovingWheels(x, WHEEL, 80.0, [18.0, 15.5])
F = weight(system, x) + wheels.force_at(0.0, system.n_dof, 2)

U, rounds = pass_over(system, mat, [F])  # the new method
system.F[:] = F                          # a method that was there before
_, V = nls.solve_nonlinear_static(system, mat, n_steps=4, sparse_tangent=True)
low = lambda u: round(-1e3 * u[::2].min(), 3)
print("deflection (mm):", low(U[0]), low(V[-1]), " rounds:", rounds)

system.assemble_stiffness({"rail": EI, "bed": Ballast(K_BED), "settled": Ballast(K_BED)})
system.assemble_mass(rho)
f, _ = system.solve_modal(n_modes=1)     # another one; the bed touches everywhere
print("lowest frequency (Hz):", round(f[0], 3), " rigid rail:", round((K_BED / 310) ** 0.5 / 6.283185, 3))
