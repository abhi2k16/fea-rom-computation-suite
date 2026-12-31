# fea_engine Example Gallery

Seventeen runnable, self-contained scripts mirroring the structure of
[TensorMesh's Example Gallery](https://docs.tensor-mesh.com/example_gallery/index.html),
built against this package's own actual capabilities rather than the
PDE domains (Poisson, wave, Helmholtz, fluids, Maxwell) `fea_engine`
doesn't cover. Each script prints its own validation numbers to
stdout and saves one PNG (scripts 7 and 8 save several images, GIFs or `.vtu` files and need the optional `pyvista` package, script 8 also
uses `imageio`, included in the extra; on a headless Linux machine run them as `xvfb-run -a python fea_07_pyvista_visualization.py`); run any of them directly:

```
cd fea_engine/examples/gallery
python fea_01_cantilever_beam.py
```

Every filename here is prefixed `fea_` to keep it unambiguous which
package a script belongs to -- including this README itself
(`fea_README.md`). `rom_engine` has its own, separately prefixed
(`rom_`) gallery at `rom_engine/examples/gallery/`, covering that
package's reduced-order-modeling tools instead (see that folder's own
`rom_README.md`). Signatures and purposes of the functions these scripts call are on the [API reference page](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html).

| # | Script | What it shows | Cross-check used |
|---|---|---|---|
| 1 | `fea_01_cantilever_beam.py` | Linear-elastic cantilever (Quad4PlaneStress): deformed shape colored by von Mises stress, mesh-refinement convergence | FE tip deflection converges to the Euler-Bernoulli analytical value (0.29% at nx=128) |
| 2 | `fea_02_hyperelastic_neo_hookean.py` | Large-strain Neo-Hookean hyperelasticity (Tet4NeoHookean): deformed tet, load-deflection curve | Diverges from a linear-elastic reference (same tet/material) as load grows -- the real hyperelastic signature, not asserted |
| 3 | `fea_03_hertzian_contact.py` | An elastic block pressed onto a rigid circular obstacle (GapContactCurvedFriction, one contact element per bottom node) | Contact pressure distribution is checked for the expected bell shape (peaked under the obstacle, zero outside the patch). For a quantitative Hertz/wedge check see `fea_17` |
| 4 | `fea_04_plasticity_strip.py` | J2 plasticity with isotropic hardening on a plate-with-a-hole (Quad4PlasticJ2PlaneStress + the `hole_in_rectangle_mesh`) | Permanent plastic strain localizes at the hole boundary (stress-concentration-driven local yield well below nominal sigma_y) -- shown via the hardening variable `state["alpha"]`, not assumed |
| 5 | `fea_05_modal_analysis.py` | Generalized eigenproblem modal analysis (`FESystem.solve_modal()`) on a steel cantilever: first four mode shapes | First two bending-mode frequencies checked against the closed-form Euler-Bernoulli cantilever formula (agreement within ~2-3%) |
| 6 | `fea_06_topology_optimization.py` | SIMP density-based compliance topology optimization (`topopt.py`) on the short-cantilever benchmark: density evolution + compliance history | 86.8% compliance reduction at an exactly-held volume fraction -- the same signature `test_topopt.py`'s own end-to-end test validates |
| 7 | `fea_07_pyvista_visualization.py` | PyVista 3-D plots (`fea_engine.visualization`, needs `pip install fea_engine[viz]`): von Mises stress on the deformed 2-D cantilever, a 3-D Hex8 cantilever's displacement magnitude, `.vtu` export for ParaView | Tip deflections against Euler-Bernoulli `P L^3 / (3 E I)`: ratio 1.035 (2-D Quad4) and 0.989 (3-D Hex8), printed by the script |
| 8 | `fea_08_pyvista_animation_sections_rom.py` | PyVista animation, sections and ROM comparison (needs `pip install fea_engine[viz]`): a transient step response as a von Mises GIF, the first mode as a GIF, slices and a stress threshold of a 3-D Hex8 cantilever, and full-order vs POD-reconstructed fields with pointwise error at two ranks | Mode 1 frequency 21.107 Hz vs Euler-Bernoulli 20.955 Hz (ratio 1.007); step-response peak / static = 1.927 (1 % damping, below the linear limit of 2); POD rank 1 / rank 4 relative error 2.91e-2 / 4.97e-4, equal to the directly computed projection error |
| 9 | `fea_09_sparse_obstacle_contact.py` | Membrane pushed onto a rigid obstacle: `Quad4Laplace` assembly and `solve_contact_static_sparse` (routes `reduced` and `saddle`), contact set, contact force, wall time against the dense `solve_contact_static` | Routes agree with the dense solver to 1.3e-15 or better (361 to 3,481 unknowns); the KKT conditions are printed |
| 10 | `fea_10_bdf2_contact_dynamics.py` | `solve_contact_dynamics(..., scheme="bdf2")` against the default `two_step`: error against the exact modal solution of a free `Quad4Laplace` membrane, and a bar impact on a rigid wall (wall force and energy) | Observed order 1.96 / 2.03 (BDF2) against 0.92 (`two_step`); BDF2 energy rises to 1.0060 of the initial value in the impact, `two_step` does not exceed 1.000 |
| 11 | `fea_11_phase_field_crack_path.py` | Phase-field fracture (`run_sent`, AT2, spectral split) of a notched plate: straight crack in tension, turning crack in shear, load curves. About 1.5 minutes | Peak load 0.94 (tension) and 0.86 (shear) of the Griffith load for a sharp crack on the same mesh; the tension crack steps over by one element row, a mesh effect |
| 12 | `fea_12_delamination.py` | Delamination with the sharp-interface model: MMB test on AS4/PEEK (`DelaminationSpecimen`) and a DCB compared with the classical AT2 model. About 3 minutes | MMB peak 268 N against 275 N measured (NASA/TM-2002-211737) with the default long-tail law (see `../delamination_validation/` for linear softening); DCB toughness from the load curve 1.01 of the input, 0.70 with AT2 at the same length scale |
| 13 | `fea_13_homogenization.py` | Ply stiffness from fibre and epoxy with a periodic unit cell (`UnitCell`), local stresses, sheet with holes. About 10 seconds | Holes: published boundary-element values matched within 0.0003 (one entry 0.002); HTS45/LY556 ply E1 136 / E2 8.3 / G12 3.8 GPa against 136 / 7.7 / 3.75 measured, nominal constituents |
| 14 | `fea_14_viscoelastic_ply.py` | Creep and recovery of an epoxy bar, 10-year creep of a carbon/epoxy ply from its unit cell (`ViscoelasticStructure`, `ViscoelasticCell`). Epoxy data made up for illustration. About 40 seconds | Bar within 0.003% of the closed form; ply within 0.003% of the correspondence principle |
| 15 | `fea_15_viscoplasticity.py` | Cyclic loading of a metal at two speeds, thick cylinder redistributing its stress by creep, carbon/epoxy ply at three speeds (`ViscoplasticStructure`, `ViscoplasticCell`). Data made up for illustration. About 30 seconds | Cylinder within 0.002% of the exact steady creep stress; cyclic amplitude within 0.3% of the known formula |
| 16 | `fea_16_pyvista_model.py` | Structural PyVista plots (needs `pip install fea_engine[viz]`): Beam2D deformed shape, plane-stress model with supports and loads, von Mises along mid-height, iso-surfaces of x on a box | Beam tip equals Euler-Bernoulli `P L^3/(3EI)`; box probe of x recovers x; iso-surface x = 1 has area 1 |
| 17 | `fea_17_hertz_line_contact.py` | Plane-strain exact Signorini indent vs Johnson: rigid cylinder (Hertz) and wedge | Half-width 5.2% and peak pressure 1.5% vs Hertz at the load read from the reactions; inner-patch mean 1.0%. Wedge a within ~20% on the same modest mesh |
| 18 | `fea_18_crack_3d.py` | A quarter-circular corner crack grows through a square bar in tension (`PhaseFieldFE3D`, 5,324 bricks). Also writes a `.vtu` file for ParaView. About 1 minute | Illustration; the model itself is validated in `examples/phase_field_3d` |

## Nested gallery: mesh optimization

[`mesh_optimization/`](mesh_optimization/README.md) is a separate folder of four scripts for `fea_engine.mesh_optimization.optimize_mesh` (package module, not the book HTML):

| Script | What it shows | Cross-check used |
|---|---|---|
| `mesh_optim0.py` | Aspect-quality refinement of a deliberately perturbed rectangle | Mean quality and the fraction of elements above the target both rise; area is preserved |
| `mesh_optim1.py` | ZZ1 relative energy error on an L-bracket in bending | Global ZZ1 % falls while elements concentrate at the re-entrant corner |
| `mesh_optim2.py` | ZZ1 on a Tri3 cantilever | Tip deflection moves toward Euler-Bernoulli `PL³/(3EI)` |
| `mesh_optim3.py` | ZZ1 on a plate with a hole in tension | Elements concentrate at the hole; von Mises peaks on the hole boundary |

```
cd fea_engine/examples/gallery/mesh_optimization
python mesh_optim0.py
python build_html.py
```

## Related: solver-backend benchmark

`../fea_scipy_vs_torch_gpu_benchmark.py` (one level up, not part of
this numbered gallery since it's an environment-dependent benchmark
rather than a fixed-result example) times `FESystem.solve_static()`
across SciPy's sparse direct solve, PyTorch's sparse CG on CPU, and
the same CG on CUDA, over a sweep of mesh sizes. Needs a working
CUDA-enabled torch install to produce the GPU curve -- see its own
docstring for details, known environment pitfalls (a NumPy-version
compatibility issue in `mesh_transform.py`'s vectorized-assembly path
was found and fixed while developing this script), and how to run it.

## Notes

- Every script uses real, already-tested `fea_engine` code paths
  (`FESystem.solve_static()`/`solve_nonlinear_static()`/`solve_modal()`,
  `nonlinear_solver.py`, `topopt.py`) -- nothing here is standalone
  physics reimplemented for the plot.
- `fea_engine` is a structural-mechanics-only package (no Poisson,
  diffusion, wave, Helmholtz, or fluid-mechanics element types), so
  this gallery does not attempt those TensorMesh categories. 
- Material properties are chosen per-example to make the physics
  visually legible (e.g. a softer "rubber-like" modulus for the
  contact and plasticity examples so the deformation/plastic zone is
  visible at a reasonable magnification) -- not tuned to hide or
  exaggerate any result beyond what's needed for a readable plot.

## See also

[`../delamination_validation/`](../delamination_validation/README.md) compares delamination predictions (DCB, ENF, MMB) with two published experimental data sets.
