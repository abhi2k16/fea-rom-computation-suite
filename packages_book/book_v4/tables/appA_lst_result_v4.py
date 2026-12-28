i = int(np.argmin(np.linalg.norm(mesh.nodes - [120, 60, 10], axis=1)))
print("node", i, "unknowns", 3 * i, "to", 3 * i + 2)
print("by unknown:", np.round(np.asarray(U)[3 * i:3 * i + 3], 5))
print("by node:   ", np.round(U.nodal[i], 5))

uy = U.component("uy", nodes="PULL")                     # one direction, one group
print("uy at the end:", round(uy.min(), 5), "to", round(uy.max(), 5))

stress = system.von_mises(U)                             # one value per node, averaged
k = int(np.argmax(stress))
print("largest stress", round(float(stress[k]), 1), "MPa at", mesh.nodes[k].round(1))

force = system.reactions(U).component("uy", nodes="CLAMP").sum()
print("force at the clamp:", round(force, 3), "N")
