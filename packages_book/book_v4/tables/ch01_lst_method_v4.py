from scipy.sparse.linalg import spsolve

def pass_over(system, mat, loads, tol=1e-9, max_iter=50):
    """Equilibrium for a sequence of loads; each solution is the first guess for the next."""
    u, free, out, rounds = np.zeros(system.n_dof), system.free_dofs, [], []
    for F in loads:
        for it in range(max_iter):
            r = (F - system.assemble_internal_force(u, mat))[free]
            if np.linalg.norm(r) <= tol * np.linalg.norm(F):
                break
            K = system.assemble_tangent_stiffness(u, mat, sparse=True)[free][:, free]
            u[free] += spsolve(K.tocsc(), r)
        else:
            raise RuntimeError("no equilibrium found")
        out.append(u.copy()); rounds.append(it)
    return np.array(out), rounds
