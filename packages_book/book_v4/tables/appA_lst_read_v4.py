import numpy as np
from fea_engine import FESystem, Hex8Solid3D, Material
from fea_engine.material import D_solid3d
from fea_engine.mesh_io import read_mesh

mesh = read_mesh("plate.inp", dim=3)                     # nodes, elements, named sets
print({name: len(ids) for name, ids in mesh.node_sets.items()})
assert mesh.check_quality(Hex8Solid3D(), verbose=False)
print("size (mm):", np.ptp(mesh.nodes, axis=0).round(3))

steel = Material(E=210e3, nu=0.3, rho=7.85e-9)           # N, mm, s, as in the file
system = FESystem(mesh, Hex8Solid3D(), sparse=True)
system.assemble_stiffness(D_solid3d(steel))
system.fix_dofs("CLAMP", ["ux", "uy", "uz"])             # supports and loads by name
system.add_nodal_force("PULL", "uy", -4000.0)
U = system.solve_static()
