# Mesh optimization gallery

Nested example gallery for `fea_engine.mesh_optimization` (package docs, not the book).

`optimize_mesh(mesh, criterion, max_iter=..., fraction=...)` refines a **Tri3** mesh until `criterion(mesh)` reports convergence. The criterion is a callback `(converged, error_e)` so the same loop can improve **element quality** (no solve) or a **ZZ1 relative energy error** after a plane-stress solve. Refinement is Rivara longest-edge bisection from `adaptivity.py` — new nodes are edge midpoints; there is no CAD remesh.

| Script | Criterion | Geometry |
|---|---|---|
| `mesh_optim0.py` | aspect quality | perturbed rectangle |
| `mesh_optim1.py` | ZZ1 | L-bracket in bending |
| `mesh_optim2.py` | ZZ1 | cantilever, tip vs beam theory |
| `mesh_optim3.py` | ZZ1 | plate with a hole in tension |

```
cd fea_engine/examples/gallery/mesh_optimization
python mesh_optim0.py
python mesh_optim1.py
python mesh_optim2.py
python mesh_optim3.py
python build_html.py
```

Then serve `html/` (`python -m http.server 8766` in that folder) and open http://127.0.0.1:8766/ . Generated `.html` files are gitignored; the PNG figures next to the scripts are the committed gallery output.
