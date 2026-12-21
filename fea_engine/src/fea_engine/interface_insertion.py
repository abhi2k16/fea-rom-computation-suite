# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
interface_insertion.py -- insertion of zero-thickness cohesive interfaces into a 2-D mesh (item 151).

Part 1, ``insert_interfaces``: duplicate nodes along chosen internal edges and create ``Cohesive2D`` connectivity
(``[minus a, minus b, plus a, plus b]``, tangent a -> b, normal = tangent rotated +90 degrees, the plus side on the
normal side). For every node, the elements around it are grouped by connectivity through the edges that are NOT
inserted; each group receives its own copy of the node, so any edge set (a few edges, a whole crack path, every interior
edge) gives a consistent mesh, including crack tips and branches.

Part 2, ``AdaptiveInterfaceInserter``: extrinsic insertion during an explicit run. Each call tests the candidate edges
with the mixed-mode criterion  beta = sqrt((T_n / sigma_n)^2 + (T_s / sigma_s)^2) >= 1  on the tractions supplied by a
callback, splits the nodes of the edges that pass, copies displacements and velocities to the new nodes, and returns
the new mesh; the caller rebuilds the ``FESystem`` (only the affected nodes and elements change; the mass of a split
node is shared between its copies by the element groups they belong to). The cohesive element starts from the bulk
traction at insertion (``ExtrinsicCohesiveLaw``), so no force jump occurs.

References (methods in this module are adopted from):
  - M. Ortiz, A. Pandolfi (1999), "Finite-deformation irreversible cohesive elements for three-dimensional crack-
    propagation analysis", Int. J. Numer. Methods Eng. 44:1267-1282
  - A. Pandolfi, M. Ortiz (2002), "An efficient adaptive procedure for three-dimensional fragmentation simulations",
    Eng. Comput. 18:148-159
  - G. H. Paulino, K. Park, W. Celes, R. Espinha (2010), "Adaptive dynamic cohesive fracture simulation using nodal
    perturbation and edge-swap operators", Int. J. Numer. Methods Eng. 84:1303-1343
  - K. D. Papoulia, C.-H. Sam, S. A. Vavasis (2003), "Time continuity in cohesive finite element modeling", Int. J.
    Numer. Methods Eng. 58:679-701
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass, field
import numpy as np

__all__ = ["InsertionResult", "insert_interfaces", "interior_edges", "AdaptiveInterfaceInserter"]


@dataclass
class InsertionResult:
    nodes: np.ndarray            # (n_new, 2)
    elements: np.ndarray         # (n_elem, k) bulk connectivity on the new nodes
    interfaces: np.ndarray       # (n_if, 4) cohesive connectivity [minus a, minus b, plus a, plus b]
    parent: np.ndarray           # (n_new,) original node of every new node
    edges: np.ndarray            # (n_if, 2) original node pair of every interface (tangent direction a -> b)
    interface_elements: np.ndarray = None   # (n_if, 2) (minus element, plus element) of every interface
    copy_of: dict = field(default_factory=dict)   # (original node, element) -> new node
    edge_map: dict = field(default_factory=dict)  # not inserted interior edge (original ids) -> new edge ids
    meta: dict = field(default_factory=dict)

    def to_multiblock(self, bulk="bulk", interface="if"):
        """``MultiBlockMesh`` with a bulk block and an interface block (empty interface block is omitted)."""
        from .mesh import MultiBlockMesh
        blocks = {bulk: self.elements}
        if len(self.interfaces):
            blocks[interface] = self.interfaces
        return MultiBlockMesh(nodes=self.nodes, blocks=blocks, dim=2)

    def expand(self, vector, npn=2):
        """Copy a nodal vector (n_old * npn,) onto the new nodes (every copy inherits its parent's value)."""
        v = np.asarray(vector, float).reshape(-1, npn)
        return v[self.parent].ravel()


def _edge_key(a, b):
    return (a, b) if a < b else (b, a)


def interior_edges(elements):
    """Dictionary ``{(a, b): [element, ...]}`` of the edges (sorted node pairs) shared by exactly two elements."""
    edge_el = {}
    for e, conn in enumerate(elements):
        k = len(conn)
        for i in range(k):
            edge_el.setdefault(_edge_key(int(conn[i]), int(conn[(i + 1) % k])), []).append(e)
    return {k: v for k, v in edge_el.items() if len(v) == 2}


def insert_interfaces(nodes, elements, edges="all"):
    """Insert cohesive interfaces (see the module docstring).

    ``edges``: ``"all"`` (every interior edge), a list of node pairs, or ``callable(p0, p1) -> bool`` called with the
    end-point coordinates of every interior edge. Edges that are not interior (boundary edges) or not in the mesh raise
    ``ValueError``. Returns an ``InsertionResult``."""
    nodes = np.asarray(nodes, float)
    elements = [list(map(int, c)) for c in elements]
    interior = interior_edges(elements)
    if isinstance(edges, str):
        if edges != "all":
            raise ValueError("insert_interfaces: edges must be 'all', a list of node pairs or a callable")
        chosen = set(interior)
    elif callable(edges):
        chosen = {k for k in interior if edges(nodes[k[0]], nodes[k[1]])}
    else:
        chosen = set()
        for a, b in edges:
            key = _edge_key(int(a), int(b))
            if key not in interior:
                raise ValueError(f"insert_interfaces: edge {key} is not an interior edge of the mesh")
            chosen.add(key)
    # group the elements around each node by connectivity through non-inserted edges
    node_elems = {}
    for e, conn in enumerate(elements):
        for n in conn:
            node_elems.setdefault(n, []).append(e)
    copy_of = {}                                       # (node, element) -> new node id
    new_nodes, parent = [], []
    for n in range(len(nodes)):
        els = node_elems.get(n, [])
        uf = {e: e for e in els}

        def find(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x
        for key, pair in interior.items():
            if n in key and key not in chosen:
                a, b = pair
                if a in uf and b in uf:
                    uf[find(a)] = find(b)
        roots = {}
        for e in els:
            r = find(e)
            if r not in roots:
                roots[r] = len(new_nodes)
                new_nodes.append(nodes[n]); parent.append(n)
            copy_of[(n, e)] = roots[r]
        if not els:
            new_nodes.append(nodes[n]); parent.append(n)       # an unused node keeps one copy
    new_elements = np.array([[copy_of[(n, e)] for n in conn] for e, conn in enumerate(elements)], dtype=int)
    interfaces, iedges, ielems = [], [], []
    for key in sorted(chosen):
        a, b = key
        e0, e1 = interior[key]
        t = nodes[b] - nodes[a]
        nrm = np.array([-t[1], t[0]])
        cen = lambda e: np.mean(nodes[elements[e]], axis=0)
        # plus side = the element on the normal side of the edge
        minus, plus = (e0, e1) if np.dot(cen(e1) - nodes[a], nrm) > 0 else (e1, e0)
        interfaces.append([copy_of[(a, minus)], copy_of[(b, minus)], copy_of[(a, plus)], copy_of[(b, plus)]])
        iedges.append([a, b])
        ielems.append([minus, plus])
    edge_map = {}
    for key, (e0, _e1) in interior.items():
        if key not in chosen:
            edge_map[key] = _edge_key(copy_of[(key[0], e0)], copy_of[(key[1], e0)])
    return InsertionResult(np.array(new_nodes), new_elements,
                           np.array(interfaces, dtype=int).reshape(-1, 4), np.array(parent, dtype=int),
                           np.array(iedges, dtype=int).reshape(-1, 2),
                           np.array(ielems, dtype=int).reshape(-1, 2), copy_of, edge_map,
                           {"n_inserted": len(chosen), "n_interior_edges": len(interior)})


class AdaptiveInterfaceInserter:
    """Extrinsic insertion during a run (see the module docstring). The object tracks the CURRENT mesh.

    ``candidates``: interior edges (node pairs of the current mesh) that may open. ``edge_traction_fn(u, inserter)``
    returns an ``(n_candidates, 2)`` array of the (normal, shear) bulk traction on ``inserter.candidates`` for the
    displacement ``u``. ``check(u)`` returns the ``(edge, traction)`` pairs whose criterion ``beta`` is at least 1;
    ``insert(u, v, passed)`` splits those edges and returns a dict with the new ``nodes``, ``elements``, cumulative
    ``interfaces`` (connectivity), ``u`` and ``v`` (copied to the duplicated nodes) and ``tractions`` (a dict
    ``{row of interfaces: (normal, shear) bulk traction at insertion}`` for the newly created interfaces). Candidate
    edges and the existing interfaces are renumbered through the node copies."""

    def __init__(self, nodes, elements, candidates, sigma_n, sigma_s, edge_traction_fn, npn=2):
        self.nodes = np.asarray(nodes, float)
        self.elements = np.asarray(elements, int)
        self.candidates = [_edge_key(int(a), int(b)) for a, b in candidates]
        self.sigma_n, self.sigma_s = float(sigma_n), float(sigma_s)
        self.edge_traction_fn = edge_traction_fn
        self.npn = int(npn)
        self.interfaces = np.zeros((0, 4), int)
        self.if_elements = np.zeros((0, 2), int)
        interior = interior_edges(self.elements)
        for c in self.candidates:
            if c not in interior:
                raise ValueError(f"AdaptiveInterfaceInserter: candidate {c} is not an interior edge")

    def criterion(self, u):
        T = np.asarray(self.edge_traction_fn(u, self), float).reshape(-1, 2)
        return np.sqrt((np.maximum(T[:, 0], 0.0) / self.sigma_n) ** 2 + (T[:, 1] / self.sigma_s) ** 2), T

    def check(self, u):
        beta, T = self.criterion(u)
        return [(self.candidates[i], T[i]) for i in np.flatnonzero(beta >= 1.0)]

    def insert(self, u, v, passed):
        edges = [c for c, _ in passed]
        res = insert_interfaces(self.nodes, self.elements, edges=edges)
        # renumber the existing interfaces through the node copies of their own elements
        old = []
        for (ma, mb, pa, pb), (me, pe) in zip(self.interfaces, self.if_elements):
            old.append([res.copy_of[(int(ma), int(me))], res.copy_of[(int(mb), int(me))],
                        res.copy_of[(int(pa), int(pe))], res.copy_of[(int(pb), int(pe))]])
        n_old = len(old)
        self.interfaces = np.vstack([np.array(old, int).reshape(-1, 4), res.interfaces])
        self.if_elements = np.vstack([self.if_elements, res.interface_elements])
        tr = {}
        for k, (a, b) in enumerate(res.edges):
            for c, T in passed:
                if _edge_key(int(a), int(b)) == _edge_key(*c):
                    tr[n_old + k] = np.asarray(T, float)
        self.candidates = [res.edge_map[c] for c in self.candidates if c in res.edge_map]
        self.nodes, self.elements = res.nodes, res.elements
        return {"nodes": res.nodes, "elements": res.elements, "interfaces": self.interfaces.copy(),
                "u": res.expand(u, self.npn), "v": res.expand(v, self.npn), "tractions": tr, "result": res}
