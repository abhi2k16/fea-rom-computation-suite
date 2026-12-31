<div align="center">

# 📘 API Reference

### `fea_engine` &nbsp;·&nbsp; `rom_engine`

![fea_engine](https://img.shields.io/badge/fea__engine-123_classes_%C2%B7_375_functions-2563eb?style=for-the-badge)
![rom_engine](https://img.shields.io/badge/rom__engine-98_classes_%C2%B7_222_functions-7c3aed?style=for-the-badge)
![python](https://img.shields.io/badge/python-3.9+-3776ab?style=for-the-badge)
![torch](https://img.shields.io/badge/torch-optional-ee4c2c?style=for-the-badge)
![license](https://img.shields.io/badge/license-MIT-16a34a?style=for-the-badge)

**Finite element analysis and reduced-order modeling in Python.**
Every public class, function and method, with signatures, purposes and executed examples.

[🧭 Which API do I need?](#part1) &nbsp;|&nbsp; [▶️ Examples](#part2) &nbsp;|&nbsp; [📚 Full inventory](#part3) &nbsp;|&nbsp; [⚠️ Gotchas](#part4)

[README](README.md) &nbsp;·&nbsp; [User guide](USER_GUIDE.md) &nbsp;·&nbsp; [Documentation index](docs/index.md) &nbsp;·&nbsp; [fea_engine](fea_engine/README.md) &nbsp;·&nbsp; [rom_engine](rom_engine/README.md) &nbsp;·&nbsp; [Changelog](CHANGELOG.md)

</div>

---

## 🗺️ How the two packages fit together

```mermaid
flowchart LR
    A[Material<br/>Mesh<br/>Element] --> B[FESystem<br/>fea_engine]
    B -->|K, M, F| C[Snapshots<br/>full-order solves]
    C --> D[PodBasis<br/>rom_engine]
    D --> E[GalerkinROM<br/>AffineDecomposition<br/>FrequencyROM ...]
    E --> F[Fast online solves<br/>sweeps, optimisation, UQ]
    B -.->|optional| G[(PyTorch<br/>CPU / GPU / autograd)]
    E -.->|optional| G
    style B fill:#2563eb,color:#fff,stroke:#1e40af
    style D fill:#7c3aed,color:#fff,stroke:#5b21b6
    style E fill:#7c3aed,color:#fff,stroke:#5b21b6
    style G fill:#ee4c2c,color:#fff,stroke:#b91c1c
    style F fill:#16a34a,color:#fff,stroke:#166534
```

## 📊 At a glance

| | 🧱 Classes | 🔧 Functions | ⚙️ Methods | 📦 Modules |
|---|---:|---:|---:|---:|
| **`fea_engine`** | 123 | 375 | 457 | 91 |
| **`rom_engine`** | 98 | 222 | 253 | 73 |

> [!NOTE]
> The inventory (Part 3) is grouped by job. Signatures are taken from the source. A purpose is the opening sentences of the docstring, completed where an earlier edition cut the sentence short. Module descriptions and the task table are written for this reference. ★ marks names importable straight from the package. The examples in Part 2 were all executed and show real output. For explanations and more worked examples see [`USER_GUIDE.md`](USER_GUIDE.md). The same reference is the page [`API_REFERENCE.html`](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html), linked from [`README.md`](README.md), [`docs/index.md`](docs/index.md), [`fea_engine/README.md`](fea_engine/README.md) and [`rom_engine/README.md`](rom_engine/README.md). On that page, script names and API names open the source on GitHub.

## 📑 Contents

| | |
|---|---|
| [Part 1](#part1) | Task map: which API for which job |
| [Part 2](#part2) | Eight executed examples with output |
| [Part 3](#part3) | Full inventory, grouped by job |
| [Part 4](#part4) | Conventions and gotchas |

**`fea_engine`**

| Group | Modules |
|---|---|
| [Materials and meshes](#grp-fea-materials) | [`material.py`](#mod-material-py), [`materials/cohesive_laws.py`](#mod-materials-cohesive-laws-py), [`mesh.py`](#mod-mesh-py), [`mesh_files.py`](#mod-mesh-files-py), [`mesh_io.py`](#mod-mesh-io-py), [`build_mesh.py`](#mod-build-mesh-py), [`geometry/shapes.py`](#mod-geometry-shapes-py), [`mesh_transform.py`](#mod-mesh-transform-py), [`grading.py`](#mod-grading-py), [`mesh_optimization.py`](#mod-mesh-optimization-py), [`adaptivity.py`](#mod-adaptivity-py) |
| [Elements](#grp-fea-elements) | [`elements/base.py`](#mod-elements-base-py), [`elements/trusses.py`](#mod-elements-trusses-py), [`elements/beams.py`](#mod-elements-beams-py), [`elements/beams3d.py`](#mod-elements-beams3d-py), [`elements/scalar.py`](#mod-elements-scalar-py), [`elements/solids.py`](#mod-elements-solids-py), [`elements/nonlinear_solids.py`](#mod-elements-nonlinear-solids-py), [`elements/hex_tl.py`](#mod-elements-hex-tl-py), [`elements/plates.py`](#mod-elements-plates-py), [`elements/shells.py`](#mod-elements-shells-py), [`elements/shells_director.py`](#mod-elements-shells-director-py), [`elements/shells_marguerre.py`](#mod-elements-shells-marguerre-py), [`elements/cohesive.py`](#mod-elements-cohesive-py), [`elements/contact.py`](#mod-elements-contact-py) |
| [Assembly and linear analysis](#grp-fea-linear) | [`solver.py`](#mod-solver-py), [`linear_system.py`](#mod-linear-system-py), [`loads.py`](#mod-loads-py), [`boundary.py`](#mod-boundary-py), [`facet_loads.py`](#mod-facet-loads-py), [`coefficients.py`](#mod-coefficients-py), [`damping.py`](#mod-damping-py), [`mixed_assembly.py`](#mod-mixed-assembly-py), [`equation_ordering.py`](#mod-equation-ordering-py), [`iterative_solvers.py`](#mod-iterative-solvers-py), [`batched_solve.py`](#mod-batched-solve-py), [`newton_options.py`](#mod-newton-options-py) |
| [Nonlinear analysis](#grp-fea-nonlinear) | [`nonlinear_solver.py`](#mod-nonlinear-solver-py), [`constraint_elimination.py`](#mod-constraint-elimination-py), [`subcycling.py`](#mod-subcycling-py) |
| [Contact](#grp-fea-contact) | [`contact_solvers.py`](#mod-contact-solvers-py), [`contact_batch.py`](#mod-contact-batch-py), [`contact_hertz.py`](#mod-contact-hertz-py), [`mortar.py`](#mod-mortar-py) |
| [Results, checks and visualization](#grp-fea-results) | [`postprocess.py`](#mod-postprocess-py), [`recovery.py`](#mod-recovery-py), [`fields.py`](#mod-fields-py), [`series.py`](#mod-series-py), [`units.py`](#mod-units-py), [`export.py`](#mod-export-py), [`convergence.py`](#mod-convergence-py), [`visualization/pyvista_plot.py`](#mod-visualization-pyvista-plot-py), [`visualization/pyvista_glyphs.py`](#mod-visualization-pyvista-glyphs-py), [`visualization/pyvista_probes.py`](#mod-visualization-pyvista-probes-py), [`visualization/pyvista_sections.py`](#mod-visualization-pyvista-sections-py), [`visualization/pyvista_animation.py`](#mod-visualization-pyvista-animation-py), [`visualization/pyvista_comparison.py`](#mod-visualization-pyvista-comparison-py) |
| [Fracture and interfaces](#grp-fea-fracture) | [`fracture.py`](#mod-fracture-py), [`cracking.py`](#mod-cracking-py), [`interface_insertion.py`](#mod-interface-insertion-py), [`delamination.py`](#mod-delamination-py), [`cohesive_3d.py`](#mod-cohesive-3d-py), [`phase_field.py`](#mod-phase-field-py), [`phase_field_tabulated.py`](#mod-phase-field-tabulated-py), [`phase_field_anisotropic.py`](#mod-phase-field-anisotropic-py), [`phase_field_benchmarks.py`](#mod-phase-field-benchmarks-py), [`phase_field_dynamic.py`](#mod-phase-field-dynamic-py), [`phase_field_adaptive.py`](#mod-phase-field-adaptive-py), [`phase_field_delamination.py`](#mod-phase-field-delamination-py), [`phase_field_effective_toughness.py`](#mod-phase-field-effective-toughness-py), [`phase_field_sharp_interface.py`](#mod-phase-field-sharp-interface-py), [`phase_field_condensed.py`](#mod-phase-field-condensed-py), [`phase_field_specimens.py`](#mod-phase-field-specimens-py), [`phase_field_3d.py`](#mod-phase-field-3d-py) |
| [Constitutive models and unit cells](#grp-fea-constitutive) | [`homogenization.py`](#mod-homogenization-py), [`viscoelasticity.py`](#mod-viscoelasticity-py), [`viscoplasticity.py`](#mod-viscoplasticity-py), [`glassy_polymer.py`](#mod-glassy-polymer-py), [`bonded_cell.py`](#mod-bonded-cell-py), [`polymer_laws_torch.py`](#mod-polymer-laws-torch-py) |
| [Performance and differentiation](#grp-fea-performance) | [`vectorized_assembly.py`](#mod-vectorized-assembly-py), [`batched_kernels.py`](#mod-batched-kernels-py), [`batched_kernels_torch.py`](#mod-batched-kernels-torch-py), [`beam2d_reissner_vectorized.py`](#mod-beam2d-reissner-vectorized-py), [`beam2d_reissner_vectorized_torch.py`](#mod-beam2d-reissner-vectorized-torch-py), [`backend_dispatch.py`](#mod-backend-dispatch-py), [`torch_sparse_solver.py`](#mod-torch-sparse-solver-py), [`batch.py`](#mod-batch-py), [`autograd_tangent.py`](#mod-autograd-tangent-py), [`differentiable.py`](#mod-differentiable-py), [`topopt.py`](#mod-topopt-py) |

**`rom_engine`**

| Group | Modules |
|---|---|
| [Bases and projection](#grp-rom-bases) | [`pod.py`](#mod-pod-py), [`galerkin.py`](#mod-galerkin-py), [`affine.py`](#mod-affine-py), [`sampling.py`](#mod-sampling-py) |
| [Linear reduction, frequency response and bounds](#grp-rom-linear) | [`frequency.py`](#mod-frequency-py), [`greedy.py`](#mod-greedy-py), [`energy_bound.py`](#mod-energy-bound-py), [`scm.py`](#mod-scm-py), [`scm_lp.py`](#mod-scm-lp-py), [`stored_outputs.py`](#mod-stored-outputs-py), [`metrics.py`](#mod-metrics-py), [`validation.py`](#mod-validation-py), [`linear_dynamics.py`](#mod-linear-dynamics-py), [`random_vibration.py`](#mod-random-vibration-py) |
| [Systems and control](#grp-rom-control) | [`state_space.py`](#mod-state-space-py), [`balanced_truncation.py`](#mod-balanced-truncation-py), [`krylov.py`](#mod-krylov-py), [`soar.py`](#mod-soar-py), [`hankel_norm.py`](#mod-hankel-norm-py), [`loewner.py`](#mod-loewner-py), [`screening.py`](#mod-screening-py), [`passivity.py`](#mod-passivity-py) |
| [Nonlinear structural models](#grp-rom-nonlinear) | [`intrusive_nonlinear_rom.py`](#mod-intrusive-nonlinear-rom-py), [`nonlinear_rom.py`](#mod-nonlinear-rom-py), [`nnm.py`](#mod-nnm-py), [`subspace_nnm.py`](#mod-subspace-nnm-py), [`modal_derivatives.py`](#mod-modal-derivatives-py), [`mode_correction.py`](#mod-mode-correction-py), [`quadratic_manifold.py`](#mod-quadratic-manifold-py), [`nonlinear_dynamics.py`](#mod-nonlinear-dynamics-py), [`membrane_condensation.py`](#mod-membrane-condensation-py), [`membrane_expansion.py`](#mod-membrane-expansion-py), [`output_mode_selection.py`](#mod-output-mode-selection-py), [`parametric_modes.py`](#mod-parametric-modes-py), [`exact_step.py`](#mod-exact-step-py) |
| [Hyper-reduction, substructures and adaptive reduction](#grp-rom-hyper) | [`hyper_reduction.py`](#mod-hyper-reduction-py), [`cubature.py`](#mod-cubature-py), [`cms.py`](#mod-cms-py), [`domain_partition.py`](#mod-domain-partition-py), [`domain_split.py`](#mod-domain-split-py), [`interface_reduction.py`](#mod-interface-reduction-py), [`component_pod.py`](#mod-component-pod-py), [`dual_modes.py`](#mod-dual-modes-py), [`rubin_dual_basis.py`](#mod-rubin-dual-basis-py), [`adaptive_rom.py`](#mod-adaptive-rom-py), [`history_recovery.py`](#mod-history-recovery-py), [`explicit_reduced_dynamics.py`](#mod-explicit-reduced-dynamics-py) |
| [Contact and joints](#grp-rom-contact) | [`complementarity.py`](#mod-complementarity-py), [`contact_dual_basis.py`](#mod-contact-dual-basis-py), [`contact_greedy.py`](#mod-contact-greedy-py), [`contact_hyper_reduction.py`](#mod-contact-hyper-reduction-py), [`contact_rid.py`](#mod-contact-rid-py), [`contact_validation.py`](#mod-contact-validation-py), [`contact_comparison.py`](#mod-contact-comparison-py), [`friction_contact_models.py`](#mod-friction-contact-models-py), [`forced_response_hbm.py`](#mod-forced-response-hbm-py), [`hyper_reduced_hbm.py`](#mod-hyper-reduced-hbm-py), [`operator_inference.py`](#mod-operator-inference-py) |
| [Reduced-order homogenization](#grp-rom-homogenization) | [`roh_phase_field.py`](#mod-roh-phase-field-py), [`degraded_stiffness.py`](#mod-degraded-stiffness-py) |
| [Diagnostics and research modules](#grp-rom-research) | [`dataset_diagnostics.py`](#mod-dataset-diagnostics-py), [`rom_diagnostics.py`](#mod-rom-diagnostics-py), [`cross_configuration_validation.py`](#mod-cross-configuration-validation-py), [`attractor.py`](#mod-attractor-py), [`slow_fast.py`](#mod-slow-fast-py), [`neural_operator.py`](#mod-neural-operator-py), [`parameterized_latent_ode.py`](#mod-parameterized-latent-ode-py), [`reduced_basis_operator.py`](#mod-reduced-basis-operator-py), [`ensemble_uq.py`](#mod-ensemble-uq-py), [`differentiable_correction.py`](#mod-differentiable-correction-py), [`torch_linalg.py`](#mod-torch-linalg-py), [`torch_system_bases.py`](#mod-torch-system-bases-py), [`torch_contact_bases.py`](#mod-torch-contact-bases-py) |


---

<a id="part1"></a>

# 🧭 Part 1 — Which API do I need?

### Materials

| I want to... | Use | Package.module |
|---|---|---|
| Describe a material | `Material`, `D_plane_stress`, `D_plane_strain`, `EI_beam`, `Section` | `fea_engine.material` |
| Stiffness, density or thickness that varies in space | `by_position`, `by_element`, `from_material` | `fea_engine.coefficients` |

### Geometry and meshing

| I want to... | Use | Package.module |
|---|---|---|
| Make a mesh (line, rectangle, box, with hole, ...) | `rectangle_mesh`, `generate_mesh`, `Mesh`, `MultiBlockMesh` | `fea_engine.mesh`, `fea_engine.geometry` |
| Build mesh + element + system in one call | `build_system(dim=..., shape=..., physics=...)` | `fea_engine.geometry` |
| Choose how an element behaves | Element classes (`Quad4PlaneStress`, `Hex8Solid3D`, `Beam2DEulerBernoulli`, ...) | `fea_engine.elements` |
| Refine the mesh automatically | `adaptive_refine_solve` | `fea_engine.adaptivity` |
| Improve a triangle mesh from quality or ZZ1 energy error | `optimize_mesh` | `fea_engine.mesh_optimization` |

### Linear and modal FEA

| I want to... | Use | Package.module |
|---|---|---|
| Assemble, apply loads/constraints, solve | `FESystem` (`assemble_stiffness`, `assemble_mass`, `add_nodal_force`, `fix_dofs`, `solve_static`) | `fea_engine.solver` |
| Natural frequencies / mode shapes | `FESystem.solve_modal` | `fea_engine.solver` |
| Frequency response / random vibration | `solve_frequency_sweep`, `solve_random_vibration`, `HarmonicLoad`, `PSDLoad` | `fea_engine.solver`, `fea_engine.loads` |
| Time history (implicit / explicit) | `solve_transient_implicit`, `solve_transient_explicit` | `fea_engine.solver` |
| Pressure on an edge or face | facet-load functions | `fea_engine.facet_loads` |
| Springs, elastic supports, tied or linked nodes | `FESystem.add_spring`, `add_elastic_foundation`, `add_constraint`, `tie` | `fea_engine.boundary` |
| Many load cases on one stiffness matrix | `solve_batched`, `solve_static_batched` | `fea_engine.batched_solve` |
| Faster assembly on big meshes | vectorised assembly | `fea_engine.vectorized_assembly` |
| Run on GPU / torch | `FESystem(..., backend="torch", device="cuda")` | `fea_engine.solver`, `fea_engine.torch_sparse_solver` |
| Topology optimisation | SIMP optimiser | `fea_engine.topopt` |

### Nonlinear and buckling

| I want to... | Use | Package.module |
|---|---|---|
| Buckling load | `FESystem.solve_linear_buckling` | `fea_engine.solver` |
| Large deflection, plasticity, contact, snap-through | `solve_nonlinear_static`, `solve_nonlinear_arc_length`, `solve_nonlinear_displacement_control`, `solve_nonlinear_transient` | `fea_engine.nonlinear_solver` |
| Assemble nonlinear force / tangent for all elements of a block at once (Quad4PlaneStressTL) | `FESystem.assemble_internal_force(..., vectorized=True)`, `FESystem.batched = True` | `fea_engine.solver`, `fea_engine.batched_kernels` |
| Solve large nonlinear models without a dense tangent (CSR tangent + SuperLU) | `solve_nonlinear_static(..., sparse_tangent=True)`, `FESystem.assemble_tangent_stiffness(..., sparse=True)` | `fea_engine.nonlinear_solver`, `fea_engine.solver` |

### Contact and mortar

| I want to... | Use | Package.module |
|---|---|---|
| Exact frictionless contact (many nodes, static or dynamic) | `solve_contact_static_sparse`, `solve_contact_static`, `solve_contact_dynamics` | `fea_engine.contact_solvers` |
| Join two meshes that do not match | `MortarTie2D` | `fea_engine.mortar` |
| Check 2-D Hertz or wedge pressure against Johnson | `indent_hertz_cylinder`, `indent_wedge` | `fea_engine.contact_hertz` |

### Fracture and phase field

| I want to... | Use | Package.module |
|---|---|---|
| Cracks and delamination | `fracture_parameters`, `PhaseFieldFE`, `DelaminationSpecimen` | `fea_engine.fracture`, `.phase_field`, `.phase_field_specimens` |
| Phase-field fracture with a tabulated stiffness `D(d)` | `TabulatedPhaseFieldFE` | `fea_engine.phase_field_tabulated` |
| Homogenize a damaging fibre cell (matrix phase field) | `ReducedOrderHomogenization`, `ROHPhaseFieldCell` | `rom_engine.roh_phase_field` |
| Homogenize a cell whose damaged phases share one damage value | `DegradedStiffnessTable` | `rom_engine.degraded_stiffness` |

### Results and visualization

| I want to... | Use | Package.module |
|---|---|---|
| Read results by name, histories, reactions | `FEField`, `FieldSeries`, `FESystem.stress`, `.reactions` | `fea_engine.fields`, `.series`, `.recovery` |
| Export to ParaView without extra packages | `write_vtu`, `write_series` | `fea_engine.export` |
| Mesh-convergence study, manufactured solutions | `run_study`, `three_mesh_estimate`, `manufactured_body_force` | `fea_engine.convergence` |
| Plot a mesh or result in 3-D (contours, deformed shape, ParaView export) | `to_pyvista`, `plot_mesh`, `plot_field`, `plot_deformed`, `save_vtk` | `fea_engine.visualization.pyvista_plot` |
| Overlay loads, supports and reactions | `plot_model`, `plot_loads`, `plot_supports`, `plot_reactions` | `fea_engine.visualization.pyvista_glyphs` |
| Sample a field along a line or extract iso-surfaces | `sample_over_line`, `plot_over_line`, `contour_field`, `plot_isosurface` | `fea_engine.visualization.pyvista_probes` |
| Animate a transient, load path or mode shape (GIF/MP4) | `animate_history`, `animate_mode` | `fea_engine.visualization.pyvista_animation` |
| Slice, clip or threshold a 3-D result | `plot_slice`, `plot_clipped`, `plot_threshold`, `slice_field` | `fea_engine.visualization.pyvista_sections` |
| Compare a full-order and a reduced-order solution (side by side, with error) | `compare_fields`, `field_error` | `fea_engine.visualization.pyvista_comparison` |

### Reduced-order modeling

| I want to... | Use | Package.module |
|---|---|---|
| Reduce a model with POD + Galerkin | `PodBasis`, `GalerkinROM` | `rom_engine.pod`, `rom_engine.galerkin` |
| Fast parameter sweeps | `AffineDecomposition` | `rom_engine.affine` |
| Frequency-domain ROM and certified error bounds | `FrequencyROM`, greedy training, `EnergyErrorBound`, SCM bounds | `rom_engine.frequency`, `.greedy`, `.energy_bound`, `.scm`, `.scm_lp` |
| Systems-and-control MOR | `BalancedTruncationROM`, `KrylovROM`, `SOARROM`, `OptimalHankelNormROM` | `rom_engine.balanced_truncation`, `.krylov`, `.soar`, `.hankel_norm` |
| Identify modes from FRF data only | Loewner identification and screening | `rom_engine.loewner`, `.screening` |
| Nonlinear structural ROM | `IntrusiveNonlinearROM`, RBF/ICE surrogates, NNM backbones | `rom_engine.intrusive_nonlinear_rom`, `.nonlinear_rom`, `.nnm` |
| Reduced contact model | `ContactROM`, `greedy_contact_sampling`, `compare_contact_models` | `rom_engine.contact_dual_basis`, `.contact_greedy`, `.contact_comparison` |
| Cheaper nonlinear reduced models (hyper-reduction) | `ECSW`, `EmpiricalCubature`, `fit_contact_aware_ecsw` | `rom_engine.hyper_reduction`, `.cubature`, `.contact_hyper_reduction` |
| Forced vibration with friction or local nonlinearity | `ForcedHBM`, `forced_response_continuation`, `JenkinsContact` | `rom_engine.forced_response_hbm`, `.friction_contact_models` |
| Choose training parameters | Optimal Latin hypercube sampling | `rom_engine.sampling` |
| Compare full vs reduced results | metrics | `rom_engine.metrics` |

> [!TIP]
> Start with `FESystem` (`fea_engine.solver`). Almost every workflow is: material, mesh, element, `FESystem`, then assemble, apply loads and constraints, solve. Hand the resulting `K`, `M`, `F` arrays to `rom_engine` to reduce.

---

<a id="part2"></a>

# ▶️ Part 2 — Examples

> [!NOTE]
> All of these ran successfully. Paths assume you run from `computation-suite` (the first lines add both `src` folders to `sys.path`; if you installed the packages with pip you can drop that line). The complete runnable script is at the end of this part.

```python
import sys, numpy as np
sys.path[:0] = ["fea_engine/src", "rom_engine/src"]
```

### ▶️ E1 — FEA: static plane-stress cantilever

```python
from fea_engine import Material, D_plane_stress, Quad4PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh
mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
mesh = rectangle_mesh(Lx=0.4, Ly=0.2, nx=24, ny=12)
sys_ = FESystem(mesh, Quad4PlaneStress(), thickness=0.02)
sys_.assemble_stiffness(D_plane_stress(mat), thickness=0.02)
tip = mesh.nodes_on_line(axis=0, value=0.4)
sys_.add_nodal_force(tip, dof_index=1, total_force=-20000.0)
sys_.fix_dofs(mesh.nodes_on_line(axis=0, value=0.0), [0, 1])
U = sys_.solve_static()
print("nodes", len(mesh.nodes), "dofs", sys_.n_dof, "mean tip U_y = %.4e m" % U[2 * tip + 1].mean())
```

**Output:**

```text
nodes 325 dofs 650 mean tip U_y = -1.7969e-04 m
```

### ▶️ E2 — FEA: one-call model with geometry.build_system

```python
from fea_engine.geometry import build_system
s2, m2, e2 = build_system(dim=2, Lx=0.4, Ly=0.2, nx=24, ny=12)
print(type(e2).__name__, "nodes", len(m2.nodes))
```

**Output:**

```text
Quad4PlaneStress nodes 325
```

### ▶️ E3 — FEA: natural frequencies (Euler-Bernoulli cantilever)

```python
from fea_engine.geometry import generate_mesh
from fea_engine.material import Section, EI_beam
from fea_engine.elements import Beam2DEulerBernoulli
m = Material(E=210e9, nu=0.3, rho=7800.0)
beam = FESystem(generate_mesh(dim=1, L=1.0, n=40), Beam2DEulerBernoulli())
beam.assemble_stiffness(EI_beam(m, Section(A=0.01, I=8.33e-6)))
beam.assemble_mass(m.rho * 0.01)
beam.fix_dofs([0], [0, 1])
f, shapes = beam.solve_modal(n_modes=3)
EI = 210e9 * 8.33e-6; rhoA = 7800 * 0.01
ref = [(1.8751**2) / (2 * np.pi) * np.sqrt(EI / (rhoA * 1.0**4)), (4.6941**2) / (2 * np.pi) * np.sqrt(EI / (rhoA * 1.0**4))]
print("freq_hz =", np.round(f, 2), "| analytic modes 1-2 =", np.round(ref, 2))
```

**Output:**

```text
freq_hz = [  83.8   525.18 1470.52] | analytic modes 1-2 = [ 83.8  525.18]
```

### ▶️ E4 — FEA: geometrically nonlinear cantilever (Reissner beam), load ramp

```python
from fea_engine.mesh import Mesh
from fea_engine import elements
from fea_engine.nonlinear_solver import solve_nonlinear_static
E, nu, A, I, L, n = 210e9, 0.3, 1e-3, 8.33e-7, 1.0, 8
G = E / (2 * (1 + nu)); x = np.linspace(0, L, n + 1).reshape(-1, 1)
nb = FESystem(Mesh(nodes=np.hstack([x, 0 * x]), elements=np.array([[i, i + 1] for i in range(n)]), dim=1), elements.Beam2DReissner())
nb.fix_dofs([0], [0, 1, 2]); matb = (E, G, A, I, 1.0); nb.assemble_stiffness(matb)
P = 0.8 * 3 * E * I / L**2          # tip load giving a large deflection
nb.F[:] = 0.0; nb.F[3 * n + 1] = P
lf, Uh = solve_nonlinear_static(nb, matb, n_steps=20)
lin = P * L**3 / (3 * E * I)
print("linear tip deflection %.4f m, nonlinear %.4f m (load factors %d)" % (lin, Uh[-1][3 * n + 1], len(lf)))
```

**Output:**

```text
linear tip deflection 0.8000 m, nonlinear 0.5472 m (load factors 21)
```

### ▶️ E5 — ROM: POD + Galerkin on the E1 model (8 snapshots, 6 modes)
Continues from E1 (reuses `sys_`, `mat`, `tip`).

```python
from rom_engine import PodBasis, GalerkinROM
sys_.assemble_mass(mat.rho * np.eye(2))
rng = np.random.default_rng(0); snaps = np.zeros((sys_.n_dof, 8))
for i in range(8):
    sys_.F[:] = 0.0
    sys_.add_nodal_force(tip, dof_index=1, total_force=-20000.0 * rng.uniform(0.5, 1.5))
    snaps[:, i] = sys_.solve_static()
basis = PodBasis().fit(snaps, n_modes=6, M=sys_.M)
rom = GalerkinROM(basis).reduce_system(sys_.K, M=sys_.M, F=sys_.F)
x_full, q = rom.solve_static()
print("modes", basis.V.shape[1], "energy captured %.6f" % basis.energy_captured(), "reduced size", len(q), "full size", sys_.n_dof)
print("ROM vs full-order solve (same load): max abs diff = %.2e" % np.abs(x_full - sys_.solve_static()).max())
fz, _, _ = rom.solve_modal(); print("first ROM frequencies (Hz):", np.round(np.sort(np.real(fz))[:3], 1))
```

**Output:**

```text
modes 6 energy captured 1.000000 reduced size 6 full size 650
ROM vs full-order solve (same load): max abs diff = 6.91e-06
first ROM frequencies (Hz): [  129.1  6524.1 11039.1]
```

### ▶️ E6 — ROM: affine decomposition, K(mu) = mu1\*K1 + mu2\*K2 (two-region beam)

```python
from fea_engine.mesh import MultiBlockMesh
from rom_engine import AffineDecomposition
bm = generate_mesh(dim=1, L=1.0, n=60)
mb = MultiBlockMesh(nodes=bm.nodes, blocks={"r1": bm.elements[:30], "r2": bm.elements[30:]}, dim=bm.dim)
emap = {"r1": Beam2DEulerBernoulli(), "r2": Beam2DEulerBernoulli()}
def assemble(a, b):
    s = FESystem(mb, emap); s.assemble_stiffness({"r1": a, "r2": b}); s.fix_dofs([0], [0, 1]); return s
K1, K2 = assemble(1.0, 0.0).K, assemble(0.0, 1.0).K
free = np.asarray(assemble(1, 1).free_dofs); ix = np.ix_(free, free)
Fv = np.zeros(assemble(1, 1).n_dof); Fv[-2] = 1.0; Ff = Fv[free]
def full(a, b):
    return np.linalg.solve(a * np.array(K1)[ix] + b * np.array(K2)[ix], Ff)
tr = [(1, 1), (2, 1), (1, 2), (0.5, 1), (1, 0.5), (3, 2), (0.7, 2.5), (2.5, 0.8)]
Sn = np.column_stack([full(a, b) for a, b in tr])
V = PodBasis().fit(Sn, n_modes=6).V
aff = AffineDecomposition([np.array(K1)[ix], np.array(K2)[ix]], theta_func=lambda mu: [mu[0], mu[1]]).project(V)
mu = (1.7, 1.3)
Kr = aff.assemble_reduced(mu); xr = V @ np.linalg.solve(Kr, V.T @ Ff); xf = full(*mu)
print("reduced size", Kr.shape[0], "full size", len(Ff), "| rel. error at unseen mu = %.2e" % (np.linalg.norm(xr - xf) / np.linalg.norm(xf)))
```

**Output:**

```text
reduced size 6 full size 120 | rel. error at unseen mu = 2.00e-09
```

### ▶️ E7 — ROM: frequency response of a modal ROM
Continues from E3 (reuses `beam`).

```python
from scipy.linalg import eigh
from rom_engine import FrequencyROM
Kb, Mb = np.array(beam.K)[np.ix_(beam.free_dofs, beam.free_dofs)], np.array(beam.M)[np.ix_(beam.free_dofs, beam.free_dofs)]
ev, Vm = eigh(Kb, Mb); wn = np.sqrt(ev)
Fb = np.zeros(beam.n_dof); Fb[-2] = 1000.0; Fbf = Fb[np.asarray(beam.free_dofs)]
fr = FrequencyROM.from_MCK(Mb, Kb, Vm[:, :6], rayleigh=(2.0, 1e-5))
om = np.linspace(0.2, 1.5, 40) * wn[0]
H = fr.frequency_response(om, Fbf, output_dofs=[len(Fbf) - 2])[:, 0]
Cm = 2.0 * Mb + 1e-5 * Kb
Hf = np.array([np.linalg.solve(-w**2 * Mb + 1j * w * Cm + Kb, Fbf)[len(Fbf) - 2] for w in om])
print("6-mode FRF vs full-order sweep: rel. L2 error = %.2e" % (np.linalg.norm(H - Hf) / np.linalg.norm(Hf)))
```

**Output:**

```text
6-mode FRF vs full-order sweep: rel. L2 error = 1.08e-05
```

### ▶️ E8 — ROM: balanced truncation (state-space MOR)
Continues from E7.

```python
from rom_engine import BalancedTruncationROM
Bc = Fbf.reshape(-1, 1) / np.linalg.norm(Fbf); Co = np.zeros((1, len(Fbf))); Co[0, len(Fbf) - 2] = 1.0
# modal pre-truncation first (the guide explains why), then balanced truncation
Vr = Vm[:, :10]; Mr, Kr_, Br, Cor = Vr.T @ Mb @ Vr, Vr.T @ Kb @ Vr, Vr.T @ Bc, Co @ Vr
bt = BalancedTruncationROM.from_MCK(Mr, Kr_, Br, Cor, C=Vr.T @ Cm @ Vr, r=4)
print("stable:", bt.is_stable(), "| H-infinity error bound: %.3e" % bt.h_infinity_error_bound())
```

**Output:**

```text
stable: True | H-infinity error bound: 1.491e-08
```

> [!NOTE]
> **Notes on the examples**

- E4 uses a load of 0.8 x 3EI/L^2; the linear solution would give `0.8000 m`, the nonlinear one `0.5472 m` because the beam stiffens geometrically and rotates.
- E5's ROM frequencies are for the plane-stress block with the mass assembled in E5; they are not the beam frequencies from E3.
- Measured errors are for these specific models; they are not guarantees for yours.

---

<a id="part3"></a>

# 📚 Part 3 — Full inventory

Signature notation: `name(arg, arg=default, *, keyword_only)`; methods are written `.method(...)` and called on an instance; `Class.method(...)` marks a class or static method. A star means the name is importable from the top-level package. Icons: class, function, property, and a module that uses PyTorch. Click *Show API* to expand a module. Each module gives its import path, then the public classes and functions.

The groups follow a solve: materials and meshes, elements, assembly, nonlinear analysis and contact, results, fracture, constitutive models, then the performance options. `rom_engine` follows the same idea: a basis, a reduced model, then contact, homogenization and checks.

<a id="part3-fea"></a>

## `fea_engine` — finite element analysis

<a id="grp-fea-materials"></a>

### Materials and meshes

<a id="mod-material-py"></a>

#### 📦 `material.py`

Materials, sections and constitutive matrices (plane stress/strain, 3-D, beam rigidities, plasticity and hyperelastic material data).

Import: `fea_engine.material`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 7 classes &nbsp;·&nbsp; 🔧 13 functions</summary>

- 🧱 **`class Material(E: float, nu: float, rho: float=0.0)`** ★ — Isotropic linear-elastic material. G is derived, not stored, so E and nu can never silently disagree with G.
  - 🏷️ `.G` *(property)\*
- 🧱 **`class Section(A: float, I: float)`** ★ — Cross-section properties for 1-D (planar) beam elements.
- 🧱 **`class Section3D(A: float, Iy: float, Iz: float, J: float)`** ★ — Cross-section properties for the 3-D frame element (elements.beams3d.Beam3DEulerBernoulli): a separate dataclass from `Section` rather than extending it, since a 3-D member genuinely needs two bending axes plus torsion, not a superset of the 2-D beam's single `I`.
- 🧱 **`class PlasticMaterial1D(E: float, sigma_y: float, H: float=0.0)`** ★ — Uniaxial (1-D) elasto-plastic material: linear elastic up to sigma_y, then linear ISOTROPIC hardening with modulus H (H=0 is perfectly plastic -- flat yield plateau, no further hardening).
- 🧱 **`class PlasticMaterialJ2(E: float, nu: float, sigma_y: float, H: float=0.0)`** ★ — 3-D (or plane-strain) J2/von Mises elasto-plastic material -- the general-continuum generalization of PlasticMaterial1D above, used with elements.solids.Hex8PlasticJ2.
  - 🏷️ `.mu` *(property)* — Shear modulus.
  - 🏷️ `.kappa` *(property)* — Bulk modulus.
- 🧱 **`class NeoHookeanMaterial(E: float, nu: float)`** ★ — Compressible Neo-Hookean hyperelastic material, used with elements.solids.Tet4NeoHookean.
  - 🏷️ `.mu` *(property)\*
  - 🏷️ `.kappa` *(property)\*
- 🔧 **`j2_radial_return_3d(eps_voigt, eps_p_n, alpha_n, mat)`** ★ — One elastic-predictor/radial-return step of small-strain J2 (von Mises) plasticity with linear isotropic hardening: the 3-D generalization of TrussPlastic2D's 1-D return map.
- 🔧 **`j2_radial_return_plane_stress(eps_ps_trial, eps_p_n_voigt6, alpha_n, eps33_n, mat, tol=1e-10, max_iter=30)`** ★ — Simo & Taylor (1986), "A return mapping algorithm for plane stress elastoplasticity": the plane-stress-specific extension j2_radial_return_3d()'s own docstring names as needing a genuinely different treatment: plane stress constrains the return path to a 2-D subspace (sigma_33 == 0 identically), so the deviatoric radial rescaling that makes the 3-D/plane-strain case closed-form no longer applies on its own: a local Newton iteration is needed.
- 🧱 **`class PlasticMaterialJ2Kinematic(C_kin: float=0.0, gamma_AF: float=0.0)`** ★ (extends `PlasticMaterialJ2`) — PlasticMaterialJ2 + Armstrong-Frederick (1966) nonlinear kinematic hardening
- 🔧 **`j2_radial_return_3d_kinematic(eps_voigt, eps_p_n, alpha_n, beta_n, mat, tol=1e-10, max_iter=30, h_tangent=1e-07)`** ★ — One elastic-predictor/return step of small-strain J2 plasticity with COMBINED linear isotropic (H) + Armstrong-Frederick nonlinear kinematic (C_kin, gamma_AF) hardening: the general-hardening extension j2_radial_return_3d()'s own docstring and nonlinear_fem_ lessons.md both flag as needing "more general treatment" than plain radial return, because "combined isotropic-kinematic hardening breaks the fixed-flow-direction property." DERIVATION (worked from scratch below, not copied from a textbook formula, precisely because this combined-hardening case is genuinely non-standard enough that a misremembered formula is a real risk: see the Koiter-Newton corrector sign-error precedent this project's own docstrings keep citing as the cautionary tale): Flow is associative w.r.t.
- 🔧 **`neo_hookean_pk2_stress(F, mat)`** ★ — 2nd Piola-Kirchhoff stress S(F) for the compressible Neo-Hookean model in NeoHookeanMaterial's docstring, derived by direct differentiation S = 2\*dW/dC
- 🔧 **`D_plane_stress(mat)`** ★
- 🔧 **`D_plane_strain(mat)`** ★
- 🔧 **`D_solid3d(mat)`** ★
- 🔧 **`D_mindlin_plate(mat, h, k_shear=5.0 / 6.0)`** ★ — Returns (Db, Ds): bending and shear constitutive matrices for a Reissner-Mindlin plate of thickness h.
- 🔧 **`D_shell(mat, h, k_shear=5.0 / 6.0)`** ★ — Returns (Dm, Db, Ds, h): membrane, bending, and shear constitutive matrices for elements.shells.Shell4MITC, plus the thickness itself (needed separately since Dm, unlike Db/Ds, does NOT bake h in -- see below).
- 🔧 **`shell_rho_matrix(mat, h)`** ★ — Returns the 6x6 diagonal density matrix for Shell4MITC's LOCAL per-node DOF ordering (u, v, w, theta_x, theta_y, theta_z): translational entries rho\*h (all three identical: isotropic mass density, correct for any orientation of the local frame), rotary inertia rho\*h^3/12 for theta_x/theta_y (matching Quad4MindlinPlate's own rho\*h^3/12 convention for its bending rotations), and the SAME rho\*h^3/12 for the artificial drilling DOF theta_z.
- 🔧 **`EI_beam(mat, sec)`** ★ — Bending rigidity for the 1-D Euler-Bernoulli beam element.
- 🔧 **`beam3d_rigidities(mat, sec)`** ★ — (EA, GJ, EIy, EIz): the four rigidities elements.beams3d.Beam3DEulerBernoulli.stiffness() needs, bundled once so the element itself only handles the FE algebra, not material/section bookkeeping: mirrors EI_beam()'s role for the 2-D beam, generalized to three independent stiffnesses (axial, torsional, two bending) instead of one.
- 🔧 **`beam3d_mass_props(mat, sec)`** ★ — (rho\*A, rho\*Ip) -- the two mass properties Beam3DEulerBernoulli.mass() needs.

</details>

<a id="mod-materials-cohesive-laws-py"></a>

#### 📦 `materials/cohesive_laws.py`

Traction-separation laws `traction(delta, state) -> (T, trial_state)`, `tangent(delta, state)`, `init_state()`, with `delta = (tangential, normal)`.

Import: `fea_engine.materials.cohesive_laws`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 5 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class CohesiveLaw()`** ★ — Base class: subclasses implement `traction`; `tangent` defaults to a central difference.
  - `.init_state()`
  - `.traction(delta, state)`
  - `.tangent(delta, state)`
  - `.damage(state)`
- 🧱 **`class BilinearCohesiveLaw(K, t_n, t_s, G_Ic, G_IIc, onset='quadratic', propagation='bk', eta=1.0, alpha=1.0, viscosity=0.0, residual_stiffness=0.0, tangent_mode='consistent', ...)`** ★ (extends `CohesiveLaw`) — Mixed-mode bilinear (linear softening) damage law.
  - `.init_state()`
  - `.traction(delta, state, commit=False)`
  - `.tangent(delta, state)`
- 🧱 **`class ExponentialCohesiveLaw(t_max, d_c, beta=1.0, K_c=None)`** ★ (extends `CohesiveLaw`) — Decoupled exponential law (Xu-Needleman / Camacho-Ortiz style, irreversible).
  - `.init_state()`
  - `.traction(delta, state)`
- 🧱 **`class ExtrinsicCohesiveLaw(t_n, t_s, G_c, K_pen, blend=0.02)`** ★ (extends `CohesiveLaw`) — Linear-softening law for interfaces INSERTED during a run (item 151, part 2): there is no initial elastic branch, the traction at zero opening equals the bulk traction at insertion (no force jump).
  - `.init_state()`
  - `.state_from_traction(T_n, T_s)` — State of an interface inserted where the bulk traction is (`T_n`, `T_s`).
  - `.traction(delta, state)`
- 🧱 **`class UserCohesiveLaw(fun, init=None, penalty_stiffness=1.0)`** ★ (extends `CohesiveLaw`) — Wrap `fun(delta, state) -> (T, state)` (state is a dict, `init` its initial value).
  - `.init_state()`
  - `.traction(delta, state)`
- 🔧 **`energy_check(law, mode='I', n_steps=4000, d_end=None)`** ★ — Dissipated energy per unit area of a monotonic single-mode loading to complete failure: the area under the traction-separation curve (mode "I" normal opening, "II" shear).

</details>

<a id="mod-mesh-py"></a>

#### 📦 `mesh.py`

Mesh containers and structured mesh generators (lines, rectangles, boxes), node selection helpers (`nodes_on_line`, ...) and multi-block meshes with per-block elements.

Import: `fea_engine.mesh`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 17 functions</summary>

- 🧱 **`class Mesh(nodes: np.ndarray, elements: np.ndarray, dim: int, point_data: dict=field(default_factory=dict), cell_data: dict=field(default_factory=dict), field_data: dict=field(default_factory=dict))`** ★
  - `.register_point_data(name, array)` — Attach a per-node field (any array whose first axis has length == len(self.nodes)) under `name` in self.point_data, mirroring TensorMesh's Mesh.register_point_data(). Returns self (chainable), matching that same convention, so a caller can build up a mesh-with-results via `mesh.register_point_data("u", u).register_point_data("v", v)` before saving/plotting it.
  - `.register_element_data(name, array)` — Attach a per-element field (any array whose first axis has length == len(self.elements)) under `name` in self.cell_data, mirroring TensorMesh's Mesh.register_element_data(). Returns self (chainable), same reasoning as register_point_data() above.
  - `.nodes_on_line(axis, value, tol=1e-09)` — 1-D/2-D selector: axis in {0:x, 1:y}.
  - `.nodes_on_plane(axis, value, tol=1e-09)` — 3-D selector: axis in {0:x, 1:y, 2:z}.
  - `.compute_boundary_mask(store_as='is_boundary')` — topology-derived boundary-node detection, complementing nodes_on_line()/nodes_on_plane() above: those only work when the boundary of interest happens to be axis/plane-aligned (a straight coordinate value); this works for ANY mesh shape, including curved or otherwise non-axis-aligned domains (a Gmsh-authored fillet/hole boundary, an off-center hole, ...), the same "is_boundary" concept TensorMesh's own generators precompute (Meshes page, "Boundary identification").
  - `.check_quality(elem_formulation, verbose=True)` — Evaluate the Jacobian determinant at every Gauss point of every element using elem_formulation's OWN shape functions and Gauss order (see element.Element): generic across any element type, no per-shape special-casing needed here.
  - `.check_angles(limit=15.0, verbose=True)` — Smallest corner angle (degrees, 2-D); `min_angles(nodes, elements)` gives it for every element.
  - `.add_element_set(name, element_ids)`, `.element_phase(names, default=None)` — Named element groups, and the region number of every element.
  - `.check_grading(growth_ratio_cap=None, verbose=True)` — Realized neighbor-to-neighbor element-size-ratio diagnostic: complements check_quality()'s detJ-based inversion/degeneracy check with the OTHER thing mesh grading can get wrong: every element can be individually well-shaped (check_quality() green) and the mesh can still jump abruptly in size between neighbors, which check_quality() alone never flags.
- 🧱 **`class MultiBlockMesh(nodes: np.ndarray, blocks: dict, dim: int, point_data: dict=field(default_factory=dict), cell_data: dict=field(default_factory=dict), field_data: dict=field(default_factory=dict))`** ★ — A mesh with MORE THAN ONE element topology sharing one node array.
  - `.register_point_data(name, array)` — Same contract as Mesh.register_point_data() -- see that method's own docstring.
  - `.register_element_data(block_name, name, array)` — Per-block analogue of Mesh.register_element_data(): the block whose field is being attached must be named explicitly (block_name), since MultiBlockMesh has no single "the elements" array to infer a length from the way Mesh does.
  - `.nodes_on_line(axis, value, tol=1e-09)`
  - `.nodes_on_plane(axis, value, tol=1e-09)`
  - `.compute_boundary_mask(store_as='is_boundary')` — MultiBlockMesh analogue of Mesh.compute_boundary_mask() -- same edge-/face-adjacency mechanism (an edge/face shared by exactly one element, across ALL blocks combined into one shared adjacency map, since two elements from DIFFERENT blocks can legitimately share a boundary -- e.g. a Gmsh "recombine" mesh's leftover triangles bordering its paired quads), but `_elem_faces_3d()`'s own corner-count dispatch already handles mixed element node-counts per call, so no extra per-block branching is needed here beyond iterating every block's own connectivity into the SAME adjacency dict before checking which edges/faces are unshared.
  - `.total_elements()`
  - `.elements_of_type(block_name)` — Convenience accessor for code (e.g. plotting) that wants one block's raw connectivity array without reaching into .blocks directly: mirrors the flat .elements array every single-type Mesh already exposes, one block at a time.
  - `.check_quality(elem_formulations, verbose=True)` — Generalizes Mesh.check_quality() across blocks: elem_formulations is a dict with the SAME keys as self.blocks, each value the Element instance to check that block against. Reports a single pass/fail across the whole mesh, plus a per-block element count.
- 🔧 **`line_mesh(L, n, x0=0.0)`** ★ — n 2-node line elements spanning [x0, x0+L] -- for 1-D beam elements.
- 🔧 **`rectangle_mesh(Lx, Ly, nx, ny, x0=0.0, y0=0.0)`** ★
- 🔧 **`rectangle_with_hole_mesh_quarter(a, b, R, nr, ntheta, grade_p=2.0)`** ★ — One quadrant of a rectangle with a circular hole at the origin, mapped/transfinite mesh (hole boundary -> outer rectangle edge).
- 🔧 **`rectangle_mesh_from_partitions(x_coords, y_coords)`** ★ — Structured Quad4 mesh from EXPLICIT (possibly non-uniform) x/y coordinate arrays: generalizes rectangle_mesh()'s uniform np.linspace to any strictly increasing partition, so callers can grade element size (fine near a feature, coarse in the far field) without leaving the structured, axis-aligned-quad family.
- 🔧 **`weld_meshes(mesh_a, mesh_b, tol=1e-09)`** ★ — Merge two 2-D Quad4 meshes sharing one node array's worth of coincident boundary nodes into a single connected Mesh: e.g. stitching a near-feature mapped block (rectangle_with_hole_mesh_ quarter) to a plain/graded extension block along their shared edge.
- 🔧 **`rectangle_with_hole_mesh_quarter_full(a, b, R, nr, ntheta, grade_p=2.0, n_extend=None, extend_grade=2.0)`** ★ — rectangle_with_hole_mesh_quarter(), fixed for a != b (elongated quadrants): that function traces its outer boundary at UNIFORMLY SPACED ANGLES, so for a >> b or b >> a almost every ray lands on the SHORT edge and only a couple reach the LONG edge -- e.g. for a=0.5, b=0.1, ntheta=10, only 2 of the 11 rays reach x=a, leaving that edge (often the physically important one, e.g. a clamped boundary) almost unresolved and a few percent of the rectangle's area unmeshed between the traced boundary and the true corner.
- 🔧 **`mirror_mesh(mesh, mirror_x=False, mirror_y=False, tol=1e-09)`** ★ — Mirror a 2-D Quad4 mesh across x=0 and/or y=0, welding nodes that land on the mirror line so the result is one clean connected mesh.
- 🔧 **`hole_in_rectangle_mesh(Lx, Ly, hole_center, R, nr, ntheta, grade_p=2.0, n_extend=None, extend_grade=2.0, weld_tol=1e-09)`** ★ — A circular hole ANYWHERE inside a (not necessarily symmetric) rectangle [0,Lx] x [0,Ly]: the generalization of rectangle_with_hole_mesh_quarter_full() beyond "hole at the origin of an already-quarter-symmetric domain" (that function's own docstring explains ITS generalization, over the plain rectangle_with_hole_mesh_quarter(), to a != b; this one generalizes over hole PLACEMENT).
- 🔧 **`hole_in_rectangle_mesh_graded(Lx, Ly, hole_center, R, nr, ntheta, h_far, growth_ratio=None, n_extend=None, weld_tol=1e-09)`** ★ — hole_in_rectangle_mesh(), but `grade_p`/`extend_grade` are DERIVED from a target growth ratio (grading.py) instead of hand-picked: the actual "growth-ratio-driven grading" capability the generalized-grading design calls for, not just the geometric generalization above.
- 🔧 **`fillet_in_rectangle_mesh(Lx, Ly, corner, R, nx, ny, nr, ntheta=8, corner_grade_p=1.0)`** — A rectangle [0,Lx] x [0,Ly] with ONE corner rounded off -- `corner` is one of the rectangle's own 4 corner points (Lx,Ly), (0,Ly), (0,0), or (Lx,0) (checked against the actual rectangle, not guessed from a name/index).
- 🔧 **`notch_in_rectangle_mesh(Lx, Ly, edge, s0, s1, depth, n_left, n_mid, n_right, n_depth, n_wall)`** — A rectangle [0,Lx] x [0,Ly] with a rectangular slot cut inward from one boundary edge: the straight-walled notch geometry grading.Notch's own docstring scopes this feature to (see that class for why an arbitrary notch path was narrowed down to this).
- 🔧 **`extrude_mesh(mesh2d, Lz, nz, z0=0.0)`** ★ — Turn any Quad4 Mesh into a Hex8 Mesh by stacking nz layers along z.
- 🔧 **`box_mesh(Lx, Ly, Lz, nx, ny, nz)`** ★
- 🔧 **`box_with_hole_mesh(a, b, R, Lz, nr, ntheta, nz, grade_p=2.0)`** ★
- 🔧 **`plot_mesh_2d(mesh, ax, color='0.4', lw=0.5)`** ★
- 🔧 **`plot_mesh_3d(mesh, ax, color='0.4', lw=0.4)`** ★
- 🔧 **`plot_mesh_annotated(mesh, annotations=None, title='', figsize=(8, 6))`** ★ — 2-D mesh plot (grid via plot_mesh_2d) with a set of highlighted node groups drawn on top -- boundary conditions, loads, symmetry/free edges -- each described by one dict in `annotations`

</details>

<a id="mod-mesh-files-py"></a>

#### 📦 `mesh_files.py`

Own reader for Abaqus `.inp`, Gmsh `.msh` (text 2.2 and 4.1) and Ansys `.cdb` files, with named sets. How to use it: [User Guide](USER_GUIDE.md#s-12).

Import: `fea_engine.mesh_files`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class UnsupportedMeshFile()`** (extends `ValueError`) — The file is of a kind this reader does not know (another format, a binary file).
- 🧱 **`class IncompleteMeshFile()`** (extends `UnsupportedMeshFile`) — The file makes nodes or elements by commands, so any reader of its tables would return only a part of the mesh.
- 🔧 **`read_mesh_file(path, dim)`** — Read an Abaqus, Gmsh or Ansys text file (chosen by content); `dim`: 1, 2 or 3, the dimension of the elements to keep.

</details>

<a id="mod-mesh-io-py"></a>

#### 📦 `mesh_io.py`

Read meshes of other programs: Abaqus, Gmsh and Ansys text files with `mesh_files.py`, other formats and writing through `meshio` (optional dependency).

Import: `fea_engine.mesh_io`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`mesh_from_meshio(raw, dim)`** — Convert an in-memory `meshio.Mesh` into a `Mesh` (single element type) or `MultiBlockMesh` (more than one), the meshio-object analogue of geometry.gmsh_engine.UnifiedGeometryEngine._extract_ mesh() -- deliberately mirroring that method's own two behaviors: dim: which TOPOLOGICAL dimension of cell to keep (1/2/3) -- e.g. dim=2 keeps only triangle/triangle6/quad/quad8 cells, dropping any "line" cells the file also carries as boundary markers, the same way _extract_mesh(dim=2) only ever fetches Gmsh elements of that dimension.
- 🔧 **`read_mesh(filepath, dim, **kwargs)`** — Read a mesh file into a `Mesh`/`MultiBlockMesh` with `node_sets` and `element_sets`. Extra arguments go to `meshio.read()`, which is then always used.
- 🔧 **`mesh_to_meshio(mesh)`** — Convert a `Mesh` or `MultiBlockMesh` into an in-memory `meshio.Mesh`, carrying over `.point_data` and, per-block, `.cell_data` if the mesh has any registered ( register_point_data()/register_element_data()): the reverse direction of mesh_from_meshio().
- 🔧 **`write_mesh(mesh, filepath, **kwargs)`** — Write a `Mesh`/`MultiBlockMesh` to any file format `meshio` can write (inferred from `filepath`'s extension, or forced via `file_format=` in `**kwargs`).

</details>

<a id="mod-build-mesh-py"></a>

#### 📦 `build_mesh.py`

Single entry point that decides from a feature list whether to grade a mesh, picks the generator, and refuses combinations that would give a bad mesh.

Import: `fea_engine.build_mesh`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class RectangleWithHole(Lx, Ly, hole_center=None, hole_radius=None, n_ring=12)`** ★ — The one geometry this dispatcher currently understands end-to-end on BOTH mesh-generation front ends: a rectangle [0,Lx] x [0,Ly] with at most one circular hole.
  - `.detect_features()`
- 🔧 **`build_mesh(geometry, target_size, element_formulation, growth_ratio=None, nr=8, n_extend=None)`** ★ — The Phase 4 dispatcher: always calls `geometry.detect_features()` and decides FOR ITSELF whether/how to grade, instead of requiring the caller to notice "this geometry is complex" and reach for a differently-named function.

</details>

<a id="mod-geometry-shapes-py"></a>

#### 📦 `geometry/shapes.py`

Parametric shapes (plates with holes, notches, fillets, L-shapes, ...) producing meshes.

Import: `fea_engine.geometry.shapes`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`generate_mesh(dim, shape=None, mirror=None, **kwargs)`** — dim: 1, 2, or 3.
- 🔧 **`default_element(dim, shape=None, physics=None)`** — Returns a freshly constructed default Element instance for this dim (+ optional physics, e.g. 'beam' vs 'truss' at dim=1, or 'plane_stress' vs 'plate' at dim=2 -- see ELEMENT_DEFAULTS).
- 🔧 **`build_system(dim, shape=None, physics=None, thickness=1.0, mirror=None, **mesh_kwargs)`** — The full pipeline in one call: dimension -> mesh -> element -> FESystem, ready for boundary conditions/loads/assembly/solve (see README sections A-K for what comes next, chosen by which `physics` you asked for).

</details>

<a id="mod-mesh-transform-py"></a>

#### 📦 `mesh_transform.py`

Mesh-wide reference-element/Jacobian precomputation cache used by the vectorised assembly path. (Some functions use PyTorch, optional.)

Import: `fea_engine.mesh_transform`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🧱 **`class MeshTransformation(mesh, formulation, gauss_order=None, connectivity=None, backend='numpy', device='cpu')`** — Precomputed, mesh-wide reference-element/Jacobian data for one (mesh, element formulation, Gauss order) combination.
- 🔧 **`interpolate_point_data(mesh_transform, field)`** — Interpolate a nodal (`point_data`-style) field to every Gauss point of every element in `mesh_transform`.
- 🔧 **`interpolate_point_data_gradient(mesh_transform, field)`** — Physical-space GRADIENT of a nodal field at every Gauss point of every element in `mesh_transform`: the `grad<name>` half of `interpolate_point_data()` above (TensorMesh's Forms page: "grad + key in point_data ... automatic: request it by name, do not pass anything extra").

</details>

<a id="mod-grading-py"></a>

#### 📦 `grading.py`

Mesh-grading / element-size functions (graded refinement towards features), shared by the structured and unstructured mesh front ends.

Import: `fea_engine.grading`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 6 classes &nbsp;·&nbsp; 🔧 8 functions</summary>

- 🧱 **`class MeshGradingError()`** ★ (extends `Exception`) — Raised when a requested mesh-grading plan cannot be satisfied (an impossible growth ratio, a not-yet-implemented feature type), or by the build_mesh dispatcher when an element formulation with rotational bending DOFs is asked to consume a mesh topology that hasn't been verified safe for it.
- 🔧 **`graded_partition(start, end, n, grade=1.0, dense_at='start')`** ★ — Monotonic 1-D partition of n+1 points between start and end, via a power law (grade=1.0 -> uniform; grade>1.0 -> points bunched toward the `dense_at` end, since s**grade rises slowly near s=0 for grade>1).
- 🔧 **`geometric_partition(start, end, n, ratio=1.0, dense_at='start')`** ★ — Segments that grow by a constant factor.
- 🔧 **`partition_from_density(density, start, end, n, samples=4001)`** ★ — Equal integral of `density` in every segment; |u''|^(2/3) spreads the energy error of linear elements evenly.
- 🔧 **`growth_ratio_of_partition(coords)`** ★ — Max ratio between any two ADJACENT segment lengths in a 1-D partition (`coords` need only be strictly monotonic, not uniform).
- 🔧 **`grade_for_growth_ratio(n, growth_ratio, dense_at='start', grade_max=50.0, tol=0.001, max_iter=60)`** ★ — Solve, by bisection, for the largest power-law exponent `grade` such that `graded_partition(0, 1, n, grade, dense_at)`'s realized growth ratio does not exceed `growth_ratio`.
- 🧱 **`class Hole(center: tuple, radius: float, n_ring: int=12, h_min: float=None)`** ★ — A circular hole needing local mesh refinement -- the feature `rectangle_with_hole_mesh_quarter_full` already handles, now expressed declaratively instead of as bare positional parameters.
- 🧱 **`class Fillet(corner: tuple, radius: float, n_ring: int=8, h_min: float=None)`** ★ — A rounded corner -- geometrically a Hole restricted to the single quadrant at `corner` (a full hole needs 4 quadrants around its center; a fillet needs exactly the 1 quadrant that rounds the corner).
- 🧱 **`class EdgeBias(axis: int, dense_at: str, h_first: float, growth_ratio: float=DEFAULT_GROWTH_RATIO)`** ★ — Boundary-layer-style grading along one direction of a structured block: fine at one end (`h_first`), growing outward at up to `growth_ratio`.
- 🧱 **`class Notch(path: list, depth: float, n_ring: int=6, h_min: float=None)`** ★ — A rectangular (right-angle) slot cut inward from a straight boundary edge closing the gap this class's own predecessor left open.
- 🧱 **`class GradingPlan(features: list, h_far: float, growth_ratio: float, warnings: list=field(default_factory=list))`** ★ — The output of `plan()`: a validated feature list plus the derived growth-ratio-respecting grading exponent for each feature.
  - `.grade_for(feature)` — The power-law exponent for `feature`'s own n_ring/count that respects this plan's growth_ratio cap: Section 1a's grading law, parameterized by Section 1b's growth-ratio cap instead of a caller-chosen `grade_p`.
- 🔧 **`plan(features, h_far, growth_ratio=DEFAULT_GROWTH_RATIO)`** — Combine a feature list into a `GradingPlan`.
- 🔧 **`threshold_field_size(dist, h_min, h_max, dist_min, dist_max)`** ★ — Gmsh's own Threshold-field definition, reproduced exactly (see the Gmsh reference manual's Field module): size is h_min for dist <= dist_min, h_max for dist >= dist_max, and linearly interpolated in between.
- 🔧 **`dist_max_for_growth_ratio(h_min, h_far, growth_ratio=DEFAULT_GROWTH_RATIO)`** ★ — Distance band width for a Threshold field that grows from h_min at the feature boundary to h_far, without exceeding `growth_ratio` between successive "layers" of that growth: the unstructured analogue of `grade_for_growth_ratio`, grounded the same way (Section 1a/1b's geometric-progression convention): a geometric series with ratio `growth_ratio` starting at h_min reaches h_far after n = ceil(log(h_far/h_min) / log(growth_ratio)) steps, and the physical distance covered by that series is its partial sum, h_min * (growth_ratio**n - 1) / (growth_ratio - 1).

</details>

<a id="mod-mesh-optimization-py"></a>

#### 📦 `mesh_optimization.py`

Criterion-driven local refinement of Tri3 meshes. `optimize_mesh` calls `criterion(mesh) -> (converged, error_e)` and bisects the worst elements with Rivara longest-edge bisection (same algorithm as `adaptivity.refine_triangle_mesh_longest_edge`). Quality criteria need no solve; ZZ1 uses the existing nodal stress recovery. There is no CAD remesh. Gallery: `fea_engine/examples/gallery/mesh_optimization/`.

Import: `fea_engine.mesh_optimization`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🔧 13 functions</summary>

- 🔧 **`split_quads_to_tri3(mesh, diagonal='first')`** ★ — Return a Tri3 Mesh; Quad4 cells are split on the (0, 2) diagonal, or with `diagonal='short'` each on its shorter one.
- 🔧 **`swap_edges(mesh, groups=None, max_pass=50)`** ★ — Better triangles from the same nodes by swapping common edges; edges between different `groups` stay. Returns `(mesh, number of swaps)`. Use it before quality refinement.
- 🔧 **`element_areas(mesh)`**, **`signed_element_areas(mesh)`** ★ — Positive / signed triangle areas.
- 🔧 **`element_quality(mesh, criteria='aspect')`** ★ — Per-element quality in [0, 1]. `aspect` is 4√3 A / (a²+b²+c²); `radius` is 2r/R; `angle` is min corner / 60°. Equilateral is 1; inverted elements score 0.
- 🔧 **`quality_criterion(mesh, criteria='aspect', quality=0.8, ratio=0.6)`** ★ — Converged when at least `ratio` of elements have quality ≥ `quality`. `error_e = max(0, quality - q_e)`.
- 🔧 **`make_quality_criterion(...)`** ★ — `criterion(mesh)` factory wrapping `quality_criterion`.
- 🔧 **`zz1_error(mesh, elem_formulation, D, U, thickness=1.0)`** ★ — Global `|W−W*| / W` and per-element `|W*_e − W_e| / W` from raw CST stress vs nodally recovered stress (ZZ 1987 recovery).
- 🔧 **`make_zz1_criterion(setup_fn, D, ...)`** ★ — Solve plane stress on every mesh, then apply `zz1_error`. `setup_fn(fesystem, mesh)` reapplies BCs and loads.
- 🔧 **`zz_relative_error(mesh, elem_formulation, D, U)`** ★ — Classical estimate of the relative error in the energy norm, and the error of each element. (`zz1_error` is close to its square.)
- 🔧 **`make_zz_criterion(setup_fn, D, elem_formulation=None, thickness=1.0, threshold=0.05)`** ★ — Criterion with the classical estimate; sparse solution.
- 🔧 **`perturb_interior_nodes(mesh, amplitude=0.25, rng=None)`** ★ — Random interior-node motion for quality examples; boundary nodes stay put.
- 🔧 **`optimize_mesh(mesh, criterion, *, max_iter=20, fraction=0.3, min_marked=1, verbose=False, boundary=None)`** ★ — Refine until `criterion(mesh)[0]` is True or `max_iter` is reached. Among elements with positive `error_e`, the worst `fraction` are bisected. Returns `(mesh, history)`.

</details>

<a id="mod-adaptivity-py"></a>

#### 📦 `adaptivity.py`

A-posteriori error estimation, element marking, conforming local mesh refinement and the solve-estimate-mark-refine loop. Use it when a mesh is too coarse near a singularity (re-entrant corner, crack tip) and you want the mesh to refine itself.

Import: `fea_engine.adaptivity`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 9 functions</summary>

- 🔧 **`element_stresses(mesh, elem_formulation, D, U)`** ★ — Per-element stress [sigma_xx, sigma_yy, sigma_xy], shape (n_elements, 3).
- 🔧 **`zz_recovery_estimator(mesh, elem_formulation, D, U)`** ★ — Zienkiewicz & Zhu (1987)-style a posteriori error estimator: build a smoother, nodally-continuous recovered stress field sigma* by area-weighted-averaging the discontinuous per-element sigma_h over every element sharing each node (a simpler averaging recovery than the full polynomial superconvergent-patch-recovery fit ZZ's original paper uses, but the same underlying idea: "recover a better field, measure distance to it"), then estimate each element's error in the ENERGY norm: eta_e = sqrt(area_e * (sigma\*_e - sigma_h,e)^T D^{-1} (sigma\*_e - sigma_h,e)) where sigma\*_e is the average of the 3 corner-recovered values on element e.
- 🔧 **`jump_residual_estimator(mesh, elem_formulation, D, U)`** ★ — Cheaper, cruder edge-stress-jump indicator: fem_implementation_ lessons.md's own point 13 ("a cheaper, cruder error indicator can produce a MORE efficient adaptive mesh than an expensive, more accurate one") is the explicit motivation for keeping this alongside zz_recovery_estimator() rather than treating ZZ as strictly superior.
- 🔧 **`fixed_fraction_marking(eta, fraction=0.3)`** ★ — Mark the top `fraction` of elements BY COUNT, ranked by eta (descending).
- 🔧 **`threshold_marking(eta, threshold_rel=0.5)`** ★ — Mark every element whose eta_e exceeds threshold_rel * max(eta).
- 🔧 **`equidistribution_marking(eta, n_target_elements)`** ★ — Mark elements whose error exceeds the level that would equidistribute the total squared (energy-norm) error evenly across n_target_elements: the standard adaptive-FEM equidistribution prescription eta_e <= TOL/sqrt(N), applied here as a marking rule (mark whatever currently exceeds that per- element share) rather than a stopping rule.
- 🧱 **`class RefinementRecord(parent_element, level)`** ★ — Parent/child tracking across one refinement step. parent_element[i] is the ORIGINAL (pre-refinement) element id new element i descended from; level[i] is its refinement depth relative to whatever `parent_level` was passed into refine_triangle_mesh_longest_edge() (0 if this was the first refinement of the original mesh).
- 🔧 **`arc_boundary(arcs, tol=1e-6)`** ★ — Boundary function that puts new outline nodes on circular arcs `[(center, radius), ...]` instead of on their chords.
- 🔧 **`refine_triangle_mesh_longest_edge(mesh, marked, parent_level=None, boundary=None)`** ★ — Rivara (1984) longest-edge conforming bisection: refines every element in `marked` (boolean array, len == n_elements) PLUS whatever additional elements the conformity-preserving propagation step requires: when triangle T's longest edge is shared with a neighbor T2 for whom that edge is NOT also T2's own longest edge, T2 is bisected first (along ITS longest edge), and this repeats outward until reaching either a boundary edge or a pair of triangles that agree on their shared longest edge.
- 🔧 **`adaptive_refine_solve(mesh, elem_formulation, D, setup_fn, thickness=1.0, estimator='zz', marking='fixed_fraction', marking_param=0.3, max_refinements=5, tol=None, verbose=False, boundary=None)`** ★ — The capstone loop: solve -> estimate -> mark -> refine -> re-solve.

</details>

<a id="grp-fea-elements"></a>

### Elements

<a id="mod-elements-base-py"></a>

#### 📦 `elements/base.py`

Abstract element base class and the contract every element implements (shape functions, B matrix, stiffness, mass, internal force).

Import: `fea_engine.elements.base`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 9 functions</summary>

- 🔧 **`gauss_legendre(n)`** — n-point 1-D Gauss-Legendre rule on [-1, 1].
- 🔧 **`gauss_product(n, dim)`** ★ — Tensor-product Gauss rule for dim in {1, 2, 3}.
- 🔧 **`tet_quadrature_4pt()`** — 4-point quadrature rule on the natural tetrahedron {r,s,t >= 0, r+s+t <= 1} (Keast/Zienkiewicz-Taylor's standard degree-2-exact rule): NOT a tensor-product rule, so it doesn't belong in gauss_product() above (that function builds a cube- shaped grid on [-1,1]^dim, appropriate for Hex8/Hex20/Quad4/Quad8, which are mapped FROM a cube/square; a simplex element like Tet10 is mapped from a triangle/tetrahedron, a genuinely different reference domain with its own quadrature theory).
- 🔧 **`tet_quadrature(order)`** — Order-PARAMETERIZED quadrature on the natural tetrahedron {r,s,t >= 0, r+s+t <= 1}, exact for any polynomial of total degree <= order: : generalizes tet_quadrature_4pt()'s single fixed (degree-2-exact) rule to a genuine runtime order parameter, the uniform `get_quadrature(order)` pattern TensorMesh's own "Elements and Quadrature" documentation page gives every one of its seven reference shapes, and gauss_product() already gives this package's own quad/hex family.
- 🔧 **`tri_quadrature_3pt()`** — 3-point quadrature rule on the natural triangle {xi,eta >= 0, xi+eta <= 1} -- the standard degree-2-exact rule (same Zienkiewicz-Taylor family as tet_quadrature_4pt() above, one simplex dimension down).
- 🔧 **`tri_quadrature(order)`** — Order-PARAMETERIZED quadrature on the natural triangle {xi,eta >= 0, xi+eta <= 1}, exact for any polynomial of total degree <= order: the 2-D sibling of tet_quadrature() above; see that function's own docstring for the full construction rationale (collapsed-coordinate/Duffy transform, scipy.special.roots_jacobi over a hand-transcribed literature table, the "checked directly" verification standard): identical reasoning, one simplex dimension down.
- 🔧 **`jacobian(dN_natural, elem_coords)`** — dN_natural: (dim, n_nodes).
- 🔧 **`jacobian_measure(dN_natural, elem_coords)`** — Like jacobian() above, but returns the length/area/volume SCALE FACTOR appropriate for any embedding, not just the dim==embedding- dimension case jacobian()'s own det(J) assumes: ordinary det(J) when the element's parametric dimension matches its embedding- space dimension (dim=2 in 2-D, dim=3 in 3-D: every isoparametric continuum element in this package), or the Gram determinant sqrt(det(J @ J.T)) when it doesn't (dim=1 with 2-D/3-D nodal coordinates: a beam or truss; dim=2 with 3-D nodal coordinates: a shell): the standard parametric curve-length/surface-area element formula.
- 🔧 **`spurious_zero_energy_modes(elem, elem_coords, D, thickness=1.0, tol=1e-08)`** — Detects hourglass (spurious zero-energy) modes introduced by reduced integration, WITHOUT needing to know the theoretical rigid-body-mode count for this element type.
- 🧱 **`class Element()`** ★
  - `.shape_and_derivs(natural_coords)` — Returns (N, dN_natural): N shape (n_nodes,), dN_natural shape (dim, n_nodes).
  - `.N_matrix(N)` — Generic block-diagonal expansion: scalar shape functions N (n_nodes,) -> (dofs_per_node, n_nodes\*dofs_per_node) matrix mapping nodal DOFs to the physical field. Valid whenever every DOF at a node is interpolated by the SAME shape function (true for Quad4/Hex8/plate translations+rotations: not true for the Hermite beam, which overrides mass() directly instead).
  - `.B_matrix(natural_coords, elem_coords)` — Physics-specific strain-displacement matrix at a natural coordinate, plus detJ.
  - `.stiffness(elem_coords, D, thickness=1.0, gauss_order=None)` — Generic Gauss-integrated element stiffness: ke = sum_gp Bᵀ D B \|J\| w * thickness.
  - `.full_stiffness(elem_coords, D, thickness=1.0)` — Exact ('full') integration: self.gauss_order points per direction: exact for this element's stiffness polynomial. The safe default (what solver.assemble_stiffness() uses when no integration scheme is specified), but KNOWN TO LOCK (be artificially stiff) for bending-dominated problems with elements that can't represent pure bending curvature without spurious shear strain: Quad4 and Hex8 in particular, see cantilever_beam_3d_fem.py and main.py's integration-scheme demo.
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)` — Uniform reduced integration: one Gauss point fewer per direction than full (minimum 1).
  - `.hourglass_stabilized_stiffness(elem_coords, D, thickness=1.0, c_hg=0.1, tol=1e-06)` — Adds a Flanagan-Belytschko/Belytschko-Bindeman-style PERTURBATION STIFFNESS to reduced_stiffness(), so reduced integration becomes safe to actually deploy instead of purely diagnostic (see that method's own docstring, and spurious_zero_energy_modes(), which this function reuses the same eigenvalue-comparison IDEA from: "any eigenvalue reduced integration reports as ~zero that full integration says should be nonzero is a spurious mode": but here CORRECTS it instead of just detecting it).
  - `.internal_force(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — Linear default: f_int = ke @ u_elem, using the SAME ke as stiffness().
  - `.tangent_stiffness(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — Linear default: K_T = ke, independent of u_elem (a linear element's tangent IS its stiffness, at every displacement).
  - `.geometric_stiffness(elem_coords, N, thickness=1.0, **kwargs)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — Generic consistent mass matrix: me = sum_gp Nmᵀ rho_matrix Nm |J| w * thickness, where rho_matrix (dofs_per_node x dofs_per_node) lets rotational DOFs carry a different inertia than translational ones (e.g. the plate's rotary inertia).
  - `.lumped_mass(elem_coords, rho_matrix, thickness=1.0)` — HRZ (Hinton-Rock-Zienkiewicz) diagonal scaling: take the DIAGONAL of the consistent mass matrix (always positive, since a consistent mass matrix is positive definite) and rescale it so that, independently for EACH translational direction, that direction's own diagonal entries sum to the exact physical total mass: so a rigid-body translation in ANY one direction alone carries the correct total mass and kinetic energy, while every lumped entry: including rotational ones: stays positive.
  - `.local_dof_names()` — Per-node DOF names in local order (what fix_dofs / add_nodal_force accept instead of an integer index), or None if this element's DOFs have no standard names.
  - `.local_dof_aliases()` — {alternative spelling: canonical name}: the element's own aliases plus the common u/v/w -> ux/uy/uz shorthand (only where the canonical name exists).
  - `.dof_index(name)` — Local index of a DOF given by name (case-insensitive, aliases and 'x'/'y'/'z' shorthand accepted) or integer; ValueError listing the valid names otherwise.

</details>

<a id="mod-elements-trusses-py"></a>

#### 📦 `elements/trusses.py`

Truss and bar elements (linear and geometrically nonlinear).

Import: `fea_engine.elements.trusses`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class TrussTL2D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the bar axis: provided only for interface completeness (e.g. mesh.check_quality()); the actual internal_force()/tangent_stiffness() below don't use it.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — mat = (E, A).
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — K_T = K_material + K_geometric (consistent linearization of internal_force() above, i.e. d(f_int)/d(u) -- verified against a finite-difference check, see the validation script): K_material = (E\*A/L0^3) * dx (x) dx -- from d(S)/du K_geometric = (S\*A/L0) * I2 -- from d(dx)/du K_geometric is the hallmark of geometric nonlinearity: even a ZERO-stiffness material would still resist transverse motion once it's carrying axial force S (this is literally what keeps a guitar string / cable taut and is why it's absent from every linear element in this package).
  - `.stiffness(elem_coords, mat, thickness=1.0)` — Initial (zero-displacement) tangent: provided so this element still satisfies the linear-element interface (e.g. an initial K for eigenvalue/pre-stress checks), NOT used by nonlinear_solver.py, which always calls tangent_stiffness() with the current, generally nonzero, displacement state.
  - `.geometric_stiffness(elem_coords, N, thickness=1.0)` — This is LITERALLY the K_geometric term already inside tangent_stiffness() above: (S\*A/L0)\*I: pulled out on its own so FESystem.assemble_geometric_stiffness() can build a buckling K_sigma from a reference axial force N (=S\*A, TENSION-POSITIVE, matching this element's own S convention) without needing a full nonlinear displacement state u_elem.
- 🧱 **`class TrussPlastic2D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the bar axis -- interface completeness only, as in TrussTL2D.
  - `TrussPlastic2D.init_state()` — Virgin material: zero plastic strain, zero accumulated plastic strain (so the initial yield stress is exactly mat.sigma_y, with no prior hardening).
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None)`
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0)` — Called once per CONVERGED load step (see solver.FESystem.commit_all_states() / nonlinear_solver.py): replays the same return map and permanently advances eps_p/alpha. Never call this mid-Newton-iteration; internal_force()/ tangent_stiffness() above are what iterations use instead.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (virgin, zero-displacement) elastic tangent -- see TrussTL2D.stiffness()'s docstring for why this exists.

</details>

<a id="mod-elements-beams-py"></a>

#### 📦 `elements/beams.py`

2-D beam elements: Euler-Bernoulli, Timoshenko, and the geometrically exact Reissner beam for large rotations.

Import: `fea_engine.elements.beams`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Beam2DEulerBernoulli()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation of x itself: used only by mesh.check_quality() for a length-positivity sanity check, NOT by stiffness()/mass() (those use the exact closed-form Hermite matrices, since EI/rho\*A are constant per element).
  - `.stiffness(elem_coords, EI, thickness=1.0)`
  - `.full_stiffness(elem_coords, EI, thickness=1.0)` — N/A for this element -- EI is constant per element, so the closed-form Hermite matrix above IS the exact integral; there is no quadrature order to vary.
  - `.reduced_stiffness(elem_coords, EI, thickness=1.0)` — Same result as full_stiffness() -- see its docstring.
  - `.mass(elem_coords, rho_A, thickness=1.0)`
  - `.geometric_stiffness(elem_coords, N, thickness=1.0)` — The standard consistent geometric ("stress stiffness") matrix for a 2-node Euler-Bernoulli beam-column under a constant axial force N (TENSION-POSITIVE, see Element.geometric_stiffness's docstring for the sign convention and why): the closed-form Przemieniecki/Cook matrix (same dof order as stiffness(): v1, theta1, v2, theta2), derived from the SAME second-order (nonlinear) part of the curvature-displacement relation that underlies large-deflection beam theory, just evaluated once at a fixed reference N instead of updated every iteration: the linear-buckling analogue of TrussTL2D's K_geometric = (S\*A/L0)\*I term for the axial element.
- 🧱 **`class Beam2DCorotational()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the (reference) bar axis: interface completeness only (mesh.check_quality()), same as TrussTL2D; internal_force()/tangent_stiffness() below don't use this.
  - `.mass(elem_coords, rho_A, thickness=1.0)` — Consistent mass matrix in the REFERENCE (undeformed) configuration: standard linear elastodynamics mass, like every other element in this package (no geometric/nonlinear correction to the mass itself, only to the stiffness). Added for flat-beam benchmark (He et al.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — mat = (E, A, I).
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — K_T = B^T @ k_local @ B + K_geo -- see class docstring.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching TrussTL2D.stiffness()/TrussPlastic2D.stiffness().
  - `Beam2DCorotational.recover_stress(elem_coords, u_elem, mat, y_fiber, xi=0.0)` — Fiber-level axial stress at a deformed state: `internal_force()` returns nodal forces only; this is the missing "traditional finite element-based stress/strain recovery" piece Hollkamp & Gordon (2008) Figs. 3-4's membrane/total stress PSDs need, and depends on the membrane-expansion module for anything upstream of this call to actually HAVE a membrane displacement to recover stress from (a bending-only ROM prediction has none).
- 🧱 **`class Beam2DReissner()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the reference axis for ALL THREE fields (u1, u2, theta): used directly by mass()'s generic Gauss loop (unlike Beam2DEulerBernoulli/Beam2DCorotational, which override mass() with a closed-form Hermite matrix and only use this for mesh.check_quality() interface completeness).
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — f_int = T @ (L0 * B^T @ [N,Q,M]): see class docstring for the strain measures, the reduced/exact-quadrature reasoning (both collapse to one midpoint evaluation here), and the local/global transform T.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — K_T = T @ K_local @ T.T, K_local = L0\*(B^T@D@B + N\*H_eps + Q\*H_gam) -- see class docstring for the full derivation.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Zero-state (linearized-about-undeformed) tangent -- same interface-completeness convention as TrussTL2D.stiffness()/ Beam2DCorotational.stiffness().
  - `.mass(elem_coords, rho, thickness=1.0)` — rho = (rhoA, rhoI): see class docstring for why the generic Gauss-loop mass (Element.mass()) is exact here with no rotation transform needed, unlike Beam2DCorotational.

</details>

<a id="mod-elements-beams3d-py"></a>

#### 📦 `elements/beams3d.py`

3-D beam / frame elements.

Import: `fea_engine.elements.beams3d`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Beam3DEulerBernoulli(ref_up=None)`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the LOCAL chord: interface completeness only (mesh quality checks), same role as Beam2DEulerBernoulli's; stiffness()/mass() below use the closed-form blocks directly, not this.
  - `.stiffness(elem_coords, rigidities, thickness=1.0, **kwargs)` — rigidities = (EA, GJ, EIy, EIz), as returned by material.beam3d_rigidities(mat, sec).
  - `.full_stiffness(elem_coords, rigidities, thickness=1.0)` — N/A -- closed-form, no quadrature order to vary (same reasoning as Beam2DEulerBernoulli).
  - `.reduced_stiffness(elem_coords, rigidities, thickness=1.0)`
  - `.geometric_stiffness(elem_coords, N, thickness=1.0)` — Reuses Beam2DEulerBernoulli's own geometric_stiffness() for BOTH bending planes: exactly the same reuse pattern _local_ matrices() above already uses for stiffness()/mass() (call it once directly for the (v, theta_z) block, once more through the _FLIP congruence transform for the (w, theta_y) block), then rotate to global with the same local frame.
  - `.mass(elem_coords, mass_props, thickness=1.0)` — mass_props = (rho\*A, rho\*Ip), as returned by material.beam3d_mass_props(mat, sec): Ip = Iy + Iz, the cross-section's polar AREA moment (mass property), NOT the torsional STIFFNESS constant J used by stiffness() (see Section3D's docstring for why these differ in general).
  - `.lumped_mass(elem_coords, mass_props, thickness=1.0)` — HRZ diagonal scaling, computed directly from THIS element's own consistent mass (not the generic base-class version, which assumes a single scalar density and a genuinely isoparametric Jacobian: neither holds here: mass_props is a 2-tuple, and this element's natural 1-D parametrization is embedded in a 3-D physical space, so a square-Jacobian assumption doesn't apply).
- 🧱 **`class Beam3DCorotational(ref_up=None)`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Linear interpolation along the reference chord: interface completeness only, same role as Beam2DCorotational's/ Beam3DEulerBernoulli's; internal_force()/tangent_stiffness() below don't use this.
  - `.internal_force(elem_coords, u_elem, rigidities, thickness=1.0, **kwargs)` — f_int = B^T @ generalized_forces: the same virtual-work transformation Beam2DCorotational's own internal_force() uses (B^T @ [N, M1, M2]), generalized to 6 natural dofs and built via _B_matrix_fd() rather than a hand-derived analytic B.
  - `.tangent_stiffness(elem_coords, u_elem, rigidities, thickness=1.0, h=1e-06, **kwargs)` — Real central-FD differentiation of internal_force(): see class docstring for why this implementation uses FD rather than an analytic (material + geometric) tangent.
  - `.stiffness(elem_coords, rigidities, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching Beam2DCorotational.stiffness().
  - `.mass(elem_coords, mass_props, thickness=1.0)` — Reference-configuration consistent mass, delegated UNMODIFIED to Beam3DEulerBernoulli.mass(): same convention every other nonlinear element in this package uses (no geometric correction to the mass itself), matching Beam2DCorotational's own choice.

</details>

<a id="mod-elements-scalar-py"></a>

#### 📦 `elements/scalar.py`

Scalar-field elements, one DOF per node, for the Laplace and Poisson equations (membrane, steady heat conduction, wave and heat equations with the mass matrix).

Import: `fea_engine.elements.scalar`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Quad4Laplace()`** (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — bilinear Quad4 shape functions.
  - `.B_matrix(natural_coords, elem_coords)` — the 2 x 4 physical gradient `[dN/dx; dN/dy]`.
  - `.stiffness(elem_coords, D, thickness=1.0, gauss_order=None)` — D is a scalar conductivity k or a 2 x 2 matrix.
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — rho a scalar or a 1 x 1 matrix (consistent).
  - `.lumped_mass(elem_coords, rho_matrix, thickness=1.0)` — HRZ lumped diagonal.
  - `.source_vector(elem_coords, q, thickness=1.0)` — consistent load vector of a source q (scalar or 4 nodal values).

</details>

<a id="mod-elements-solids-py"></a>

#### 📦 `elements/solids.py`

2-D and 3-D solid elements: quadrilateral, triangle, hexahedron, tetrahedron (linear and higher order), plane stress/strain and axisymmetric variants, plus plasticity for planar problems.

Import: `fea_engine.elements.solids`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 9 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Quad4PlaneStress()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
- 🧱 **`class Quad8PlaneStress()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
- 🧱 **`class Hex8Solid3D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
- 🧱 **`class Hex8SolidBbar()`** ★ (extends `Hex8Solid3D`)
  - `.stiffness(elem_coords, D, thickness=1.0, gauss_order=None)` — Ignores gauss_order (B-bar is only meaningful at the full 8-point rule: there is no reduced/hourglass variant of this element; use Hex8Solid3D + hourglass_ stabilized_stiffness() if a reduced-integration Hex8 is what you actually want).
  - `.full_stiffness(elem_coords, D, thickness=1.0)`
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
- 🧱 **`class Hex20Solid3D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
- 🧱 **`class Tri3PlaneStress()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)` — Constant over the element (linear shape functions), so natural_coords doesn't actually matter: kept as an argument only so this method has the same signature as every other element's B_matrix().
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)` — ke = Bᵀ D B * Area * thickness: ONE evaluation (any natural_coords works, B is constant), not a Gauss loop. detJ here is twice the physical area (the natural triangle {xi,eta>=0, xi+eta<=1} has area 1/2), matching the standard CST convention.
  - `.full_stiffness(elem_coords, D, thickness=1.0)` — N/A for this element -- constant strain, nothing for a quadrature order to refine.
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — Classic closed-form CST consistent mass: integral_A N_i N_j dA = (Area/12)\*(1 + delta_ij) for LINEAR simplex shape functions: a standard textbook result, not derived from the (inapplicable) generic Gauss loop. rho_matrix may be a scalar (isotropic rho) or a (2,2) block, matching the convention used elsewhere in this module.
  - `.lumped_mass(elem_coords, rho_matrix, thickness=1.0)` — Same HRZ idea as the base class (rescale the consistent mass's diagonal to preserve exact total mass), but computed from the closed-form Area above instead of the (inapplicable) Gauss-integrated total mass the base class's version uses.
- 🧱 **`class Tet4Solid3D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)` — Constant over the element -- natural_coords doesn't matter, kept only for interface consistency (see Tri3PlaneStress).
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)` — ke = Bᵀ D B * Volume -- ONE evaluation, not a Gauss loop (see Tri3PlaneStress's docstring for why).
  - `.full_stiffness(elem_coords, D, thickness=1.0)`
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — Classic closed-form Tet4 consistent mass: integral_V N_i N_j dV = (Volume/20)\*(1 + delta_ij) for linear simplex shape functions: the 3-D analogue of Tri3PlaneStress's Area/12 result.
  - `.lumped_mass(elem_coords, rho_matrix, thickness=1.0)` — See Tri3PlaneStress.lumped_mass()'s docstring -- same fix, dofs_per_node directions' worth of mass, not just one.
- 🧱 **`class Tet10Solid3D()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
  - `.stiffness(elem_coords, D, thickness=1.0, quad_order=None, **kwargs)` — ke = sum over the tet quadrature of Bᵀ D B * |J| * w * (1/6): see tet_quadrature_4pt()'s docstring for why this isn't the generic Gauss loop / gauss_product().
  - `.full_stiffness(elem_coords, D, thickness=1.0)` — N/A -- this element has one quadrature scheme (the 4-point rule, already exact for its straight-sided integrand), not a full/reduced distinction.
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0, quad_order=None)` — Consistent mass via the SAME quadrature stiffness() uses (N is quadratic, so Nᵀ rho N is quartic: the default 4-point rule is only exact to degree 2, so with quad_order=None this mass matrix is a good, standard engineering approximation, not machine-precision exact).
- 🧱 **`class Tri6PlaneStress()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.B_matrix(natural_coords, elem_coords)`
  - `.stiffness(elem_coords, D, thickness=1.0, quad_order=None, **kwargs)` — ke = sum over the triangle quadrature of Bᵀ D B * |detJ| * w * (1/2): see tri_quadrature_3pt()'s docstring for why this isn't the generic Gauss loop / gauss_product().
  - `.full_stiffness(elem_coords, D, thickness=1.0)` — N/A -- this element has one quadrature scheme (the 3-point rule, already exact for its straight-sided integrand), not a full/reduced distinction.
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0, quad_order=None)` — Consistent mass via the SAME quadrature stiffness() uses (N is quadratic, so Nᵀ rho N is quartic: with quad_order=None the default 3-point rule is only exact to degree 2, so this mass matrix is a good, standard engineering approximation, not machine-precision exact: identical reasoning to Tet10Solid3D.

</details>

<a id="mod-elements-nonlinear-solids-py"></a>

#### 📦 `elements/nonlinear_solids.py`

Nonlinear continuum elements: J2 plasticity (hexahedron), Neo-Hookean tetrahedron, and a total-Lagrangian quadratic tetrahedron.

Import: `fea_engine.elements.nonlinear_solids`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 5 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Hex8PlasticJ2()`** ★ (extends `Hex8Solid3D`) — Hex8Solid3D + small-strain J2 (von Mises) plasticity with linear isotropic hardening (material.PlasticMaterialJ2), via the closed- form radial-return algorithm in material.j2_radial_return_3d(): see that function's docstring for the algorithm and its consistent tangent's derivation.
  - `.init_state()`
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0, **kwargs)` — Replays the return map at every Gauss point (same pattern as TrussPlastic2D.commit_state()) and permanently advances eps_p/alpha: call once per CONVERGED load step, never mid-Newton-iteration.
- 🧱 **`class Quad4PlasticJ2PlaneStress()`** ★ (extends `Quad4PlaneStress`) — Quad4PlaneStress + small-strain J2 (von Mises) plasticity, via material.j2_radial_return_plane_stress(): the plane-stress- specific local-Newton return map (Simo & Taylor 1986) that closes the gap j2_radial_return_3d()'s own docstring names: Hex8PlasticJ2 above is 3-D/plane-strain only (closed-form radial return); a genuinely plane-stress element (free out-of-plane, sigma_33==0 enforced rather than eps_33==0) needs the local-Newton-condensed version this class drives instead.
  - `.init_state()`
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0, **kwargs)` — Replays the return map at every Gauss point (same pattern as Hex8PlasticJ2.commit_state()) and permanently advances eps_p/alpha/eps33: call once per CONVERGED load step, never mid-Newton-iteration.
- 🧱 **`class Hex8PlasticJ2Kinematic()`** ★ (extends `Hex8PlasticJ2`) — Hex8PlasticJ2 + Armstrong-Frederick nonlinear kinematic hardening (material.PlasticMaterialJ2Kinematic / material. j2_radial_return_3d_kinematic()): a SUBCLASS of Hex8PlasticJ2, not a replacement, so isotropic-only plasticity keeps working through the plain Hex8PlasticJ2 class exactly as before (same "add, don't replace" principle as every other item).
  - `.init_state()`
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0, **kwargs)` — Replays the return map at every Gauss point (same pattern as Hex8PlasticJ2.commit_state()) and permanently advances eps_p/alpha/beta: call once per CONVERGED load step, never mid-Newton-iteration.
- 🧱 **`class Tet4NeoHookean()`** ★ (extends `Tet4Solid3D`) — Tet4Solid3D + compressible Neo-Hookean hyperelasticity (material.NeoHookeanMaterial), Total-Lagrangian formulation, via material.neo_hookean_pk2_stress().
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — f_int_a = V0 * F @ S @ (dN_a/dX) for each node a, from virtual work delta_W_int = Integral_V0 S:delta_E dV0 with delta_E_IJ (from varying node a, dof i) = sym(dN_a/dX_I * F_iJ) and S symmetric: see nonlinear_solids.py's module docstring.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, h=1e-06, method='fd', **kwargs)` — method="fd" (default, UNCHANGED behavior): the central finite difference described in this class's own docstring above.
  - `.stiffness(elem_coords, mat, thickness=1.0)` — Initial (zero-displacement) tangent -- interface completeness only, matching TrussTL2D's stiffness().
- 🧱 **`class Tet10SolidTL()`** ★ (extends `Tet10Solid3D`) — Tet10Solid3D + Total-Lagrangian geometric nonlinearity, LINEAR elastic material (material.D_solid3d) applied to the Green-Lagrange strain: see this module's own comment block above for the full derivation and the deliberate quadrature/tangent choices.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — f_int = sum_gp w_gp * (V0 weight) * (F @ S @ dN/dX), the same per-Gauss-point virtual-work expression Tet4NeoHookean.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Analytic Total-Lagrangian/St.
  - `.stiffness(elem_coords, mat, thickness=1.0)` — Initial (zero-displacement) tangent -- interface completeness only, matching Tet4NeoHookean/TrussTL2D's own stiffness().
  - `.internal_force_batch(coords, u, mat, thickness=1.0, geometry=None)`, `.tangent_stiffness_batch(...)` — batched kernels, E elements at once ((E, 30) and (E, 30, 30)); own 4-point rule; `mat` a Material or a 6 x 6 matrix.
- 🧱 **`class Quad4PlaneStressTL()`** ★ (extends `Quad4PlaneStress`) — Quad4PlaneStress + Total-Lagrangian geometric nonlinearity, St. Venant-Kirchhoff law (`D_plane_stress` on the Green-Lagrange strain); `mat` is the 3x3 plane-stress matrix. Full 2x2 integration, no hourglass control; shear-locks in bending like its parent. Provides opt-in batched `internal_force_batch` / `tangent_stiffness_batch` (equal to the per-element methods to about 1e-15 relative).
  - `.internal_force(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — f_int = sum_gp w * detJ * t * B_nl(F)^T S, with F = I + du/dX and S = D E(F) (Voigt, engineering shear).
  - `.tangent_stiffness(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — Analytic K_T = sum_gp (B_nl^T D B_nl + (dN_a . S dN_b) I_2) w detJ t; symmetric, matches central differences of internal_force().

</details>

<a id="mod-elements-hex-tl-py"></a>

#### 📦 `elements/hex_tl.py`

Total-Lagrangian St. Venant-Kirchhoff hexahedra (8-node and 20-node) with a per-Gauss-point reference implementation and opt-in batched kernels for `FESystem(..., vectorized=True)`.

Import: `fea_engine.elements.hex_tl`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Hex8SolidTL(gauss_order=None)`** ★ (extends `Hex8Solid3D`) — Hex8Solid3D with Total-Lagrangian geometric nonlinearity and a St. Venant-Kirchhoff law; `mat` is the 6x6 elasticity matrix or a `Material`. Default 2x2x2 integration; shear-locks in bending like its linear parent (tip deflection 0.28 to 0.80 of Timoshenko for a 30:1 strip).
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Per-Gauss-point reference internal force.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Per-Gauss-point reference tangent.
  - `.internal_force_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — Batched internal forces (E, 3n) for E elements.
  - `.tangent_stiffness_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — Batched tangent matrices (E, 3n, 3n), Gauss-point sums folded into one matrix product.
  - `.batch_bytes_per_element(kind='tangent')` — Working-memory estimate in bytes per element for chunking.
- 🧱 **`class Hex20SolidTL(gauss_order=None)`** ★ (extends `Hex20Solid3D`) — The 20-node serendipity version; default 3x3x3 integration. `gauss_order=2` warns: the 2x2x2 rule has 6 spurious zero-energy modes per isolated element and a single-row mesh keeps them (singular tangent, Newton fails); use 3x3x3 or two elements across the width or thickness.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Per-Gauss-point reference internal force.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Per-Gauss-point reference tangent.
  - `.internal_force_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — Batched internal forces.
  - `.tangent_stiffness_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — Batched tangent matrices.
  - `.batch_bytes_per_element(kind='tangent')` — Working-memory estimate in bytes per element.

</details>

<a id="mod-elements-plates-py"></a>

#### 📦 `elements/plates.py`

Plate-bending elements (Mindlin).

Import: `fea_engine.elements.plates`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Quad4MindlinPlate()`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)`
  - `.stiffness(elem_coords, D, thickness=1.0, integration='sri')` — D here is the (Db, Ds) pair from config.D_mindlin_plate.
  - `.full_stiffness(elem_coords, D, thickness=1.0)`
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — rho_matrix = diag([rho\*h, rho\*h^3/12, rho\*h^3/12]) for translational + rotary inertia -- full integration, no locking issue for the mass matrix.

</details>

<a id="mod-elements-shells-py"></a>

#### 📦 `elements/shells.py`

Shell elements with membrane-bending coupling (MITC family, corotational variants).

Import: `fea_engine.elements.shells`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Shell4MITC(drilling_factor=0.001)`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Same bilinear Quad4 shape functions as Quad4PlaneStress / Quad4MindlinPlate: delegated, not re-derived, since all three elements share the identical isoparametric map.
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)` — D = (Dm, Db, Ds, h), as returned by material.D_shell().
  - `.full_stiffness(elem_coords, D, thickness=1.0)` — N/A: MITC4's anti-locking mechanism is the assumed shear strain FIELD, not a choice of quadrature order (unlike Quad4MindlinPlate's 'sri'); both full_stiffness() and reduced_stiffness() return the same (standard 2x2 Gauss) result. There is no reduced-integration variant of this element.
  - `.reduced_stiffness(elem_coords, D, thickness=1.0)`
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — rho_matrix = material.shell_rho_matrix(mat, h) (6x6 diag, see its docstring).
  - `.geometric_stiffness(elem_coords, N, thickness=1.0, **kwargs)` — Not implemented: shell buckling needs a genuinely different (2-D, membrane-stress-dependent) geometric stiffness formulation than the reference-axial-force convention Element. geometric_stiffness()'s scalar N expects; out of scope (shell elements are scoped for static/dynamic linear analysis only).
- 🧱 **`class Shell4MITCCorotational(drilling_factor=0.001)`** ★ (extends `Element`)
  - `.shape_and_derivs(natural_coords)` — Interface completeness only (mesh.check_quality()), same as every other nonlinear element's override of this method: internal_force()/tangent_stiffness() below don't call it.
  - `.init_state()` — building block C: the "nothing committed yet" baseline -- zero accumulated add-on stress, committed rotation equal to the u=0 reference.
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0, **kwargs)` — Advance the committed baseline to u_elem: call once per CONVERGED load step, never mid-Newton-iteration (same contract as Hex8PlasticJ2.commit_ state() et al.). `mat` plays the same role `D` plays in internal_force()/tangent_stiffness() (solver.py's commit_all_states() calls every formulation positionally the same way regardless of element type).
  - `.init_iter_state()` — One (Nxx, Nyy, Nxy) add-on membrane-stress resultant per Gauss point, initialized to zero: the mixed- formulation internal unknown this element's own coupling machinery uses when iter_state is provided. Opt-in only: a solve that never calls fesystem.init_iter_state() never sees this (default behavior, what actually ships, is unaffected).
  - `.update_iter_state(elem_coords, u_elem, delta_u_elem, D, iter_state, **kwargs)` — Advance each Gauss point's N_add by ONLY its own share of a joint-linearized Newton step, using the REALIZED correction delta_u_elem this Newton iteration actually took: NOT by re-solving N_add exactly from the current displacement (verified, both algebraically and by direct experiment in NonLin-HyROM/pilot_mixed_formulation/, to collapse back to the original ill-conditioned formula with zero benefit whenever tried).
  - `.internal_force(elem_coords, u_elem, D, thickness=1.0, iter_state=None, state=None, **kwargs)` — f_int = T(u_elem).T @ (K_local0 @ dof_local(u_elem) + _bending_membrane_coupling_force(...)): see this module's class-level comment block (steps 2-5), _local_relative_dofs()'s own docstring, and _bending_membrane_coupling_force()'s own docstring for the added bending-induced membrane term.
  - `.tangent_stiffness(elem_coords, u_elem, D, thickness=1.0, iter_state=None, state=None, method='complex_step', **kwargs)` — Analytic tangent (added as the second stage of docs/shells.md Section 4.2, replacing complex- step differentiation as the default: see _tangent_stiffness_complex_step() below, KEPT as the validation reference this was checked against, not dead code, exactly Tet10SolidTL's complex-step -> analytic naming convention).
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching Tet10SolidTL.stiffness()/Beam2DCorotational.stiffness().
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — Consistent mass matrix in the REFERENCE (undeformed) configuration: delegates directly to Shell4MITC.mass(), same convention as every other nonlinear element in this package (Beam2DCorotational.mass(), Tet10SolidTL inheriting Tet10Solid3D .mass() unmodified): no geometric/nonlinear correction to the mass itself, only to the stiffness/internal force.

</details>

<a id="mod-elements-shells-director-py"></a>

#### 📦 `elements/shells_director.py`

Director-based (finite-rotation) shell element.

Import: `fea_engine.elements.shells_director`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`director_update(t_ref, theta)`** — t' = exp_map(theta) @ t_ref -- the director rotation update.
- 🔧 **`drilling_angle_from_tangents(X_ref, x_current)`** — The closed-form, ITERATION-FREE in-plane drilling angle (docs/shells.md Section 1.3), extracted directly from geometry: no Newton solve, unlike building block A's general 3-vector `_mean_rigid_ rotation()` (which needs iteration precisely because a 3x3 rotation has no closed form for a multi-node Frechet mean; a SINGLE 2x2 in-plane deformation gradient's own polar decomposition does).
- 🔧 **`linearized_director_rotation(theta, t_ref)`** — First-order director rotation `theta x t_ref`, the linearization at `theta = 0` of the exponential update of `t_ref`.
- 🧱 **`class Shell4Director(drilling_factor=0.001, curvature='green_lagrange')`** ★ (extends `Element`) — the LINEAR (`u=0`) stiffness of a director-based shell element, independently assembled from director kinematics and validated against `Shell4MITC.stiffness()`.
  - `.shape_and_derivs(natural_coords)`
  - `.reference_directors(elem_coords)` — Returns (t_nodes (4,3), e1_0, e2_0, e3_0, local_coords).
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)` — D = (Dm, Db, Ds, h), as returned by `material.D_shell()` -- same convention as `Shell4MITC.stiffness()`.
  - `.mass(elem_coords, rho_matrix, thickness=1.0)` — Delegates to `Shell4MITC.mass()` -- the consistent mass matrix has no director/rotation-update content to differ on at this phase (no geometric-nonlinear correction to mass in EITHER element, matching every corotational element in this project's own convention, e.g. `Shell4MITCCorotational.mass()`'s own docstring).
  - `.strain_energy(elem_coords, u_elem, D, thickness=1.0)` — Total nonlinear strain energy (a scalar), Gauss-integrated from three resultant strain measures: `internal_force()`/ `tangent_stiffness()` below are its real central-difference gradient/Hessian, not independently re-derived (see class-level "TANGENT STRATEGY" comment for why).
  - `.internal_force(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — Analytic gradient of `strain_energy()` -- see class-level "TANGENT STRATEGY" comment for the full derivation record and validation numbers.
  - `.tangent_stiffness(elem_coords, u_elem, D, thickness=1.0, **kwargs)` — Fully analytic material-plus-geometric-stiffness tangent: implemented (docs/shells.md Section 3) because a real transient-dynamics workload (the wing-pipeline NNM backbone) made it worthwhile: at ~0.03s/element/iteration this is fast enough to make a multi-hundred-element, many-time-step, multi-amplitude-point NNM continuation run affordable, where the single-level-FD tangent (`_tangent_stiffness_single_fd()`, ~0.03-0.1s already, but paid per Newton iteration times every time step times every continuation point) was not.

</details>

<a id="mod-elements-shells-marguerre-py"></a>

#### 📦 `elements/shells_marguerre.py`

**`Quad4Marguerre()`** is an experimental four-node geometrically nonlinear shallow shell.

Import: `fea_engine.elements.shells_marguerre`.
It uses Marguerre–von Kármán membrane kinematics, Reissner–Mindlin bending and MITC4 transverse shear.
Use counterclockwise nodes in the projected `x, y` plane and store the stress-free initial rise in the node `z` coordinates.
DOFs are `ux, uy, w, betax, betay` at each node. The formulation assumes shallow reference slopes,
small membrane strains, moderate rotations and linear elasticity.

`Quad4Marguerre.cubature_data(coords, mat)` returns projected area weights
(4E,), bending/shear blocks (E,20,20) and two membrane callbacks. Pass
point IDs (4 times the element index plus local Gauss index) and one local
state per ID to obtain unweighted force (P,20) or tangent (P,20,20) densities.

```python
from fea_engine import D_mindlin_plate, D_plane_stress, FESystem, Quad4Marguerre

element = Quad4Marguerre()
system = FESystem(mesh, element, thickness=h)
bending, shear = D_mindlin_plate(material, h)
constitutive = (h * D_plane_stress(material), bending, shear)
system.assemble_stiffness(constitutive)
```

- `stiffness(coords, D)` gives the tangent at zero displacement. `strain_energy(coords, u, D)`,
  `internal_force(coords, u, D)` and `tangent_stiffness(coords, u, D)` use the same shell kinematics.
  All three constitutive matrices in `D` already include their thickness factors.
- `mass(coords, rho_matrix)` uses a 5×5 inertia matrix per unit projected area. For a homogeneous shell,
  the translational diagonal entries are `rho*h` and the rotary entries are `rho*h**3/12`.
- `surface_strain_points(coords, u, h)` returns the projected-area weight, top and bottom strains
  `(exx, eyy, gxy)`, and the projected position of each Gauss point. The top is the positive-`w` side.
- `internal_force_batch(coords, u, D)` and `tangent_stiffness_batch(coords, u, D)` evaluate a whole block
  (`coords` (E, 4, 3), `u` (E, 20)) with the per-element formulas; `supports_batch = True` and
  `batch_uses_geometry = False`, so `FESystem(..., batched=True)` or `vectorized=True` assembles the shell
  through them and passes only the DOF map. Agreement with the element loop: 7e-16 (force), 2e-15 (tangent).

The static checks cover force and tangent consistency, patch equilibrium, surface strain recovery,
and curved-strip refinement. The point-load roof comparison gave 0.27% RMS load-path error and a
0.02% finest-mesh limit-load change. The original 5% limit-deflection criterion missed at 6.5%
using the first tied reference marker. Using the midpoint of the two tied markers gives 1.8%.
The fixed-patch roof check converged, and the package regression exercises checkerboard stiffness
under compression. Full panel transient qualification is pending.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class Quad4Marguerre()`** ★ (extends `Element`) — Four-node shallow shell with nonlinear membrane strain and MITC4 shear.
  - `.shape_and_derivs(natural_coords)`
  - `.idx(component)`
  - `.stiffness(elem_coords, D, thickness=1.0, **kwargs)`
  - `.strain_energy(elem_coords, u_elem, D, thickness=1.0)`
  - `.internal_force(elem_coords, u_elem, D, thickness=1.0, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, D, thickness=1.0, **kwargs)`
  - `.surface_strain_points(elem_coords, u_elem, h)` — At the 2x2 Gauss points.
  - `.cubature_data(coords, mat)` — Return (area weights, linear blocks, force callback, tangent callback).
  - `.internal_force_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — (E, 20) internal forces of a block of elements; coords (E, 4, 3), u (E, 20).
  - `.tangent_stiffness_batch(coords, u, mat, thickness=1.0, geometry=None, **kwargs)` — (E, 20, 20) tangent stiffnesses (material + geometric membrane part + linear bending/shear).
  - `.mass(elem_coords, rho_matrix, thickness=1.0)`

</details>

<a id="mod-elements-cohesive-py"></a>

#### 📦 `elements/cohesive.py`

Zero-thickness 2-D cohesive interface element.

Import: `fea_engine.elements.cohesive`.


**`delamination.py`**: `graded_x(length, a0, h_fine)` (graded x coordinates), `cohesive_zone_report(fes)` (measured zone length and element count), `dcb_model(..., x_coords=, t_n=)` (`info['l_cz']`, `info['ligament']`) / `run_dcb(fes, mat, info, openings)` (opening-controlled DCB, returns eliminated system, displacements, load P), beam-theory `dcb_*` and `enf_*` compliance, energy release rate and critical load. Explicit driver: `solve_transient_explicit_nonlinear(..., callback=fn(step, t, u, v, fesystem), ledger=True, dissipation=fn)` returns `(t, U, ledger)`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class Cohesive2D(integration='lobatto', finite_rotation=False)`** (extends `Element`)
  - `.init_state()`
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0)`
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)`
  - `.mass(elem_coords, rho_matrix=None, thickness=1.0)`
  - `.lumped_mass(elem_coords, rho_matrix=None, thickness=1.0)`
  - `.critical_stiffness(elem_coords, mat, thickness=1.0)` — Largest eigenvalue of the undamaged tangent (for explicit critical time step estimates).
  - `.dissipated_energy(elem_coords, state, thickness=1.0)` — Energy dissipated so far in this element (sum over points of `G w L thickness`); needs a law that tracks `G` in its state (`BilinearCohesiveLaw`).
  - `.damage(state)` — Mean damage over the integration points (0 intact, 1 failed); 0 for a fresh state.
  - `.separation(elem_coords, u_elem)` — Local (tangential, normal) separation at the two integration points, shape (2, 2).
- 🔧 **`cohesive_dissipated_energy(fesystem, thickness=1.0)`** — Total energy dissipated by every `Cohesive2D` block of an `FESystem` (from the committed state), for the explicit driver's energy ledger: `solve_transient_explicit_nonlinear(..., ledger=True, dissipation=cohesive_dissipated_energy)`.

</details>

<a id="mod-elements-contact-py"></a>

#### 📦 `elements/contact.py`

Contact elements (penalty and Lagrange-multiplier formulations).

Import: `fea_engine.elements.contact`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 5 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🧱 **`class GapContactPenalty()`** ★ (extends `Element`)
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Unilateral spring: zero force while delta<=0 (gap open or just touching), f = k_p\*delta\*n_hat once delta>0: the gradient of the one-sided potential U = (1/2) k_p delta^2 for delta>0 (else 0), so this is virtual-work consistent with tangent_stiffness() below by construction, the same way TrussTL2D's/TrussPlastic2D's force/tangent pairs are.
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — K_T = k_p * n_hat (x) n_hat while active, else the zero matrix: literally 'zero stiffness apart, large stiffness on contact,' the status switch the whole module is named for. NOTE: K_T is discontinuous (not just its derivative) at delta=0, so this element's response is only PIECEWISE smooth; Newton-Raphson still converges fine as long as load steps don't try to jump clean over the transition in one step (see validate_contact.py, which uses enough steps to avoid this).
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching TrussTL2D.stiffness()/TrussPlastic2D.stiffness().
- 🧱 **`class GapContactCurvedFriction()`** ★ (extends `Element`)
  - `GapContactCurvedFriction.init_state()` — No prior tangential 'stick' anchor -- the first contact establishes it fresh (zero initial tangential stretch).
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None)` — Central-difference tangent of internal_force() -- see the class docstring for why this is computed numerically here.
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0)` — Called once per CONVERGED load step. Resets the stick anchor to None on separation, so a future re-contact starts fresh rather than remembering a stale tangential position.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching every other nonlinear element's stiffness().
- 🔧 **`closest_point_on_segment_2d(p, a, b)`** ★ — Closest-point projection of point p onto the line segment a->b (all length-2 array-likes).
- 🔧 **`find_contact_pairs_2d(slave_node_ids, master_segments, node_coords, search_radius)`** ★ — Broad-phase candidate-pair search.
- 🧱 **`class NodeToSegmentContact2D()`** ★ (extends `Element`) — Frictionless penalty contact between a single SLAVE node and a MASTER SEGMENT made of two ordinary mesh nodes: the "obstacle" is no longer a fixed plane/circle (GapContactPenalty/GapContactCurvedFriction above), it is itself part of a deformable body's boundary, so a real two-deformable-body contact problem is now expressible: mesh BOTH bodies normally (Quad4PlaneStress, Tri3PlaneStress, ...), discover candidate slave-node/master-segment pairs with find_contact_pairs_2d() (or supply them directly if already known), and register one NodeToSegmentContact2D per candidate pair via fesystem.add_contact_element(): no other solver-side machinery is needed; assemble_internal_force()/assemble_tangent_stiffness() already sum every registered contact element automatically (see FESystem.add_contact_element()'s own docstring), exactly the same additive mechanism GapContactPenalty already uses.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, **kwargs)` — Central-difference tangent of internal_force() -- see the class docstring for why this is computed numerically here.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching every other nonlinear/contact element's stiffness().
- 🧱 **`class NodeToSegmentContact2DFriction()`** ★ (extends `NodeToSegmentContact2D`) — Adds Coulomb stick-slip friction to NodeToSegmentContact2D: the direct node-to-segment generalization of GapContactCurvedFriction's stick/slip return map above, extended from "arc-length position along a FIXED circle" to "position along a (possibly deforming) master SEGMENT," reusing the identical stick/slip decision structure (see GapContactCurvedFriction's own _trial() docstring for the algorithm this mirrors) rather than deriving a new friction law from scratch.
  - `NodeToSegmentContact2DFriction.init_state()`
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, state=None, **kwargs)` — Central-difference tangent -- see the class docstring.
  - `.commit_state(elem_coords, u_elem, mat, state, thickness=1.0, **kwargs)` — Called once per CONVERGED load step. Resets the stick anchor to None on separation, matching GapContactCurvedFriction's commit_state() exactly.
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)` — Initial (zero-displacement) tangent -- interface completeness, matching every other nonlinear/contact element's stiffness().
- 🔧 **`closest_point_on_triangle_3d(p, a, b, c)`** ★ — Closest point of the triangle (a, b, c) to the point p (all length-3 array-likes), by the region test of Ericson, "Real-Time Collision Detection" (2005).
- 🔧 **`find_contact_pairs_3d(slave_node_ids, master_triangles, node_coords, search_radius)`** ★ — Exhaustive distance filter, the 3-D counterpart of find_contact_pairs_2d (same scope note: O(n_slave * n_triangles), adequate for small contact zones; a spatial hash would be a drop-in replacement).
- 🧱 **`class NodeToSurfaceContact3D()`** ★ (extends `Element`) — Frictionless penalty contact between one SLAVE node and a MASTER TRIANGLE of three mesh nodes, the 3-D counterpart of NodeToSegmentContact2D and the discretisation of Algorithm 1 of Nikiema et al. (2026): closest-point projection, a gap g_n = (x_s - x_proj) · n, a penalty force `alpha_p * max(-g_n, 0)` and a contact stiffness that uses the penalty and the projection.
  - `.internal_force(elem_coords, u_elem, mat, thickness=1.0, **kwargs)`
  - `.tangent_stiffness(elem_coords, u_elem, mat, thickness=1.0, consistent=True, **kwargs)`
  - `.stiffness(elem_coords, mat, thickness=1.0, **kwargs)`

</details>

<a id="grp-fea-linear"></a>

### Assembly and linear analysis

<a id="mod-solver-py"></a>

#### 📦 `solver.py`

The core: `FESystem` assembles K/M/C/F, applies loads and constraints, and runs static, modal, buckling, harmonic, random-vibration and transient solves. Almost every workflow starts here.

Import: `fea_engine.solver`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class FESystem(mesh, elem_formulation, thickness=1.0, sparse=False, backend='scipy', device='cpu')`** ★
  - `.assemble_stiffness(D, method='full', vectorized=False, accumulate=False, **kwargs)` — a repeated call replaces `K`; `accumulate=True` adds to the existing matrix. Keyword arguments are passed to the element method, for example `thickness` for `Quad4PlaneStress` or `gauss_order` for one assembly.
  - `.assemble_mass(rho_or_matrix, accumulate=False, **kwargs)` — scalar density for beams/trusses; solids and plane elements need a density matrix (`rho * np.eye(n)`), a scalar raises a ValueError that says so. A repeated call replaces M.
  - `.assemble_lumped_mass(rho_or_matrix, accumulate=False, **kwargs)` — Element-by-element HRZ lumping (element.Element.lumped_mass()) -- required before solve_transient_explicit().
  - `.assemble_damping(damping, **kwargs)` — Store a damping matrix in `C`. `damping` is a `RayleighDamping` or `FieldDamping` instance, or a raw matrix. A sparse matrix is accepted when the system was built with `sparse=True`.
  - `.assemble_geometric_stiffness(N, **kwargs)` — global geometric stiffness `K_sigma`, built from a reference axial force `N`. `N` is tension-positive. See `Element.geometric_stiffness`.
  - `.assemble_internal_force(u_global, mat, vectorized=None, chunk_size=None, **kwargs)` — Global internal-force vector F_int(u_global). `vectorized=True` (or `FESystem.batched = True`) uses the batched kernels of every block whose element has them; other blocks, stateful blocks, contact elements and springs use the loop (see `last_assembly_modes`).
  - `.assemble_tangent_stiffness(u_global, mat, vectorized=None, chunk_size=None, sparse=False, **kwargs)` — Global tangent stiffness `K_T = d(F_int)/d(u)` at the current displacement. Reassemble it at every Newton iteration. `sparse=True` returns a CSR matrix.
  - `.block_geometry(block=None, gauss_order=None)` — Reference-configuration shape gradients, JxW and DOF map of one block, cached and rebuilt when the mesh, connectivity or Gauss order change.
  - `.clear_block_geometry()` — Drop every cached block geometry.
  - `.element_dofs(elements=None)` — Global DOFs of the selected elements, (E, ndof); `n_elements` *(property)* is the element count over all blocks.
  - `.element_forces(u_global, mat, elements=None, vectorized=None, chunk_size=None, **kwargs)` — Internal force of each selected element, (E, ndof) (hyper-reduction hook; batched kernels where supported, loop otherwise). `.element_tangents(...)` gives (E, ndof, ndof).
  - `.element_forces_local(elements, U_local, mat, vectorized=None, chunk_size=None, **kwargs)` — Same, with the element displacements given directly; `.element_tangents_local(...)` likewise.
  - `.batch_support_report()` — Per block: name, element class, element count, and None or the reason the per-element loop is used.
  - `.init_state()` — Call once, before the first nonlinear solve, for any system that uses a path-dependent element.
  - `.commit_all_states(u_global, mat, **kwargs)` — Advance the committed state to the converged displacement. Call it once per load step, after Newton has converged. It does nothing if `init_state` was not called, or if the element has no state.
  - `.init_iter_state()` — Call once, before the first nonlinear solve, for any system that uses a mixed-formulation element.
  - `.update_iter_states(u_global, delta_u_global, mat, **kwargs)` — Advance the iteration state with the Newton correction that was actually applied. Call it on every Newton iteration, after the displacement is updated and before the next assembly.
  - `.fix_dofs(node_ids, dof_indices, value=0.0)` — dof_indices: which local DOF(s) at each node to constrain (0-based or by name, element-formulation-specific, e.g. 0,1 or "ux","uy"). Raises ValueError for an empty node selection, a node id outside the mesh, or a local DOF index outside `0..dofs_per_node-1`.
  - `.add_nodal_force(node_ids, dof_index, total_force)` — Split `total_force` evenly over the selected nodes, at the local DOF `dof_index`. The force is added to `F`. Raises `ValueError` for an empty selection or an out-of-range `dof_index`.
  - `.add_consistent_edge_load(node_pairs, dof_index, traction, thickness=1.0)` — Consistent nodal load for a uniform traction along a chain of 2-node edges. Each edge is weighted by its length, which matters when the node spacing is not uniform.
  - `.add_consistent_facet_load(formulation, facets, dof_index, traction, quad_order=2, thickness=1.0)` — Consistent load on edges or faces, including curved quadratic edges and 3-D faces, by Gauss quadrature on each facet.
  - `.add_spring(node_ids, dof_index, k, u_ref=0.0)`, `.add_elastic_foundation(where, dof_index, k, thickness=1.0, u_ref=0.0, quad_order=2)`, `.add_constraint(terms, value=0.0)`, `.tie(slave_nodes, master_nodes, dof_indices, offset=None, tol=1e-8)`, `.clear_constraints()` — (`fea_engine.boundary`) springs and Robin/Winkler terms are added to `K` (re-applied on every re-assembly; included in nonlinear drivers); `where` is node ids / node-set names (boundary facets with all nodes in the set) or explicit facet tuples; `terms` is `[(node, dof, coefficient), ...]`. Constraints are eliminated exactly and supported by `solve_static`, `solve_modal` and `form_linear_system` (other solvers raise `NotImplementedError`). `boundary.facets_on(system, nodes)` lists the facets.
  - `.add_contact_element(elem, node_ids, mat)` — Register a contact or constraint element on nodes of the main mesh. `mat` belongs to that element, for example `(k_p, g0, n_hat)` for `GapContactPenalty`.
  - `.add_contact_set(cset)` — Register a batched `ContactSet2D` (many node-to-segment pairs in one array call); included in force, dense and CSR tangent assembly.
  - `.eliminate_constraints()` — The system in the independent coordinates of its linear constraints (`EliminatedSystem`), for the nonlinear drivers.
  - 🏷️ `.free_dofs` *(property)\*
  - 🏷️ `.fixed_dofs_array` *(property)* — The fixed degrees of freedom as a sorted array, in the same order convention as `free_dofs`.
  - `.dof_names` / `.dof_index(name)` — the element's DOF names (e.g. `("ux","uy")`) and name-to-index lookup. `fix_dofs` and the load methods accept names, integers or a mix, and node-set names (see `Mesh.add_node_set` / `select_nodes`) wherever node ids are accepted.
  - `.units` / `.set_units(units)` — unit LABELS (`fea_engine.units.SI`, `MM_N_TONNE`, a `UnitSystem` or a preset name); results carry them in `FEField.units`. `FEField.plot(component=None, mode=0, ax=None, deform=False, scale=1.0, ...)` draws a contour (2-D) or line plot (beams) and returns the axes; `FEField.unit_of(dof)` gives the unit of one DOF.
  - `.solve_static(verbose=False, method=None, **method_kwargs)` — Solve `K u = F` on the free degrees of freedom and return the displacement as an `FEField`. With linear constraints, the default SciPy solve is used. `method="ordered"` uses the equation ordering of the mesh, and needs `sparse=True` with the SciPy backend.
  - `.solve_modal(n_modes=4)` — Generalized eigenproblem K\*phi = omega^2\*M\*phi on the free DOFs.
  - `.solve_linear_buckling(n_modes=4)` — Linear buckling factors and modes from `(K + lambda K_sigma) phi = 0` on the free degrees of freedom. Assemble `K_sigma` first with `assemble_geometric_stiffness`.
  - `.solve_transient_implicit(load, T_total, dt, beta=0.25, gamma=0.5, u0=None, v0=None)` — Newmark-beta direct time integration (default: average- acceleration, unconditionally stable for this linear, time-invariant system).
  - `.critical_timestep()` — Central-difference stability limit `2 / omega_max`, from the highest frequency of the free system. Assemble `K` and `M` first.
  - `.critical_timestep_local(wave_speed, alpha=0.9)` — Local estimate `alpha * min(l_e / c_e)` over the elements. Cheaper than `critical_timestep` on a large mesh. `wave_speed` is the element wave speed.
  - `.solve_transient_explicit(load, T_total, dt, u0=None, v0=None)` — Central-difference explicit time integration on a LUMPED mass matrix.
  - `.solve_modal_superposition(load, T_total, dt, n_modes, zeta)` — Transient response from the first `n_modes` mass-normalized modes, each integrated as a single-degree-of-freedom Newmark equation with modal damping `zeta`.
  - `.solve_harmonic(Omega, F0_vector)` — Direct complex solve of (-Omega^2\*M + i\*Omega\*C + K) U0 = F0 at a single driving frequency Omega (rad/s) -- no time marching.
  - `.solve_frequency_sweep(Omega_array, F0_vector)` — solve_harmonic() at every frequency in Omega_array (rad/s).
  - `.solve_random_vibration(freqs_hz, psd_input, F0_pattern, output_dof)` — Output power spectral density `S_out = |H|^2 S_in`. `H` is the transfer function from the load pattern `F0_pattern` to `output_dof`, from the harmonic solver.
  - `.form_linear_system(F=None, K=None)` — returns `fea_engine.linear_system.ReducedSystem`: `.K`, `.F` (free-DOF system with prescribed values moved to the right-hand side), `.free`, `.fixed`, `.u_fixed`, `.restrict(v)`, `.reduce_matrix(A)`, `.expand(u_free, include_prescribed=True)`, `.recover(u_free, label)` → `FEField`, `.solve(label, backend="scipy"|"torch", device, method, tol, max_iter)`, `.to_torch(device, dtype, sparse)` → `(K, F)` tensors, `.residual(u_free)`. `FESystem.stress/strain/von_mises` also take `vectorized=True, backend="numpy"|"torch", device="cpu"`; `FESystem.stress_tensor(U)` and `.von_mises_tensor(U)` return differentiable torch tensors.
  - `.field(data, label=None)` — wraps a full-length DOF vector or `(n_dof, k)` array as an `FEField`. `solve_static`, `solve_modal` (mode shapes) and `solve_harmonic` already return `FEField`, an `ndarray` subclass with `.component(name, nodes=None)`, `.nodal`, `.at(nodes)`, `.magnitude(nodes=None)`, `.to_dataframe()`; plain indexing still works.
  - `.stress(U=None, D=None, at="nodes")`, `.strain(U=None, at="nodes")`, `.von_mises(U=None, D=None, plane="stress", nu=None, at="nodes")`, `.reactions(U=None)` — (`fea_engine.recovery`) derived results as `FEField`s (components `sxx, syy, sxy` / `sxx, syy, szz, sxy, syz, sxz`; strains `exx ... gxy`; scalar `von_mises`; reactions named like the DOFs). `U` defaults to `solve_static()`; `D` defaults to the one given to the last `assemble_stiffness` (coefficients included). `at="elements"` returns an ndarray of element averages. Plane-strain von Mises needs `nu=`. Supported elements: Quad4/Quad8/Tri3/Tri6 plane stress, Hex8/Hex20/Tet4/Tet10 solids.
  - `.series(history, steps=None, step_name="step", step_unit=None, label="displacement", axis=0)` / `.modal_series(n_modes)` — wrap a multi-step result as a `FieldSeries` (`fea_engine.series`): `len`, iteration, `[i]`, slices, `.first`/`.last`, `.at(value, tol=None)`, `.component(name, nodes)`, `.magnitude(nodes)`, `.history(name, node, reduce=None)`, `.peak(name, nodes)`, `.to_array(layout)`, `.to_dataframe(name, nodes)`, `.plot_history(name, nodes, reduce=None)`.
  - Nonlinear drivers in `fea_engine.nonlinear_solver` (`solve_nonlinear_static`, `_arc_length`, `_displacement_control`, `_koiter_newton*`, `_transient`, contact variants) accept a keyword-only `options=NewtonOptions(...)`; see `fea_engine.newton_options`. `NewtonOptions` also carries `sparse_tangent`, `lu_ordering` and `reuse_factorization` (static, displacement-control, arc-length and nonlinear-transient drivers; others ignore them). `fea_engine.batch.map(fn, items, n_jobs=1, backend="process", on_error="raise", progress=None)` runs independent FE jobs in order.
  - `fea_engine.convergence` — `run_study(fn, resolutions, exact=None, h_of=None)` → `ConvergenceStudy` (`.errors`, `.orders`, `.order`), `observed_order(h, errors)`, `pairwise_orders(h, errors)`, `richardson(h1, u1, h2, u2, order)`, `three_mesh_estimate(h, values)`, `manufactured_body_force(u, D, x)`, `body_load(mesh, element, force)`.
  - `fea_engine.coefficients` — `by_position(fn, at="centroid"|"gauss")`, `by_element(values)`, `from_material(material_fn, builder, at=)`; pass the result as `D`, `rho` or `thickness=` to `assemble_stiffness`, `assemble_mass`, `assemble_lumped_mass` (gauss mode: consistent mass and stiffness, supported elements only, full integration; not with `vectorized=True`).
  - `fea_engine.export` — `write_vtu(path, fields=None, mesh=None, point_data=None, cell_data=None, high_order="linear", binary=False)` writes a ParaView `.vtu` (translations as a 3-vector named after the field label, other DOFs as scalars, one set per mode, `_re/_im/_abs` for complex); `write_series(basename, series, mesh=None, extra=None, ...)` writes `<basename>_NNNN.vtu` plus `<basename>.pvd` with the series steps as time.
</details>

<a id="mod-linear-system-py"></a>

#### 📦 `linear_system.py`

The constrained linear system as an object, from `FESystem.form_linear_system()`. Use it to plug in your own solver, preconditioner or reduced model.

Import: `fea_engine.linear_system`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class ReducedSystem(K: object, F: np.ndarray, free: np.ndarray, fixed: np.ndarray, u_fixed: np.ndarray, n_dof: int, slave: np.ndarray=field(default=None, repr=False, compare=False), slave_C: object=field(default=None, repr=False, compare=False), slave_g: np.ndarray=field(default=None, repr=False, compare=False))`** ★ — Constrained linear system `K u_free = F` and the maps to and from the full DOF vector.
  - `.n_free` *(property)* — Number of free degrees of freedom.
  - `.restrict(v)` — Full vector (or matrix of column vectors) -> free-DOF part.
  - `.reduce_matrix(A)` — Free-free block of another full matrix (e.g. `M`, `C`, a geometric stiffness).
  - `.expand(u_free, include_prescribed=True)` — Free-DOF vector (or `(n_free, k)` columns) -> full-size array, zeros at constrained DOFs.
  - `.recover(u_free, label='displacement', include_prescribed=True)` — Like `expand`, but returns an `FEField` when the parent system is known.
  - `.solve(label='displacement', backend='scipy', device='cpu', method='auto', tol=1e-08, max_iter=None)` — Solve and recover.
  - `.to_torch(device='cpu', dtype=None, sparse=None)` — `(K, F)` as torch tensors on `device` (float64 by default) for your own torch solver or differentiable pipeline.
  - `.residual(u_free)` — `K u_free - F` for a candidate reduced solution.

</details>

<a id="mod-loads-py"></a>

#### 📦 `loads.py`

Load descriptions: nodal patterns, harmonic loads, PSD (random-vibration) loads and time histories.

Import: `fea_engine.loads`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 4 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class LoadPattern(node_ids: np.ndarray, dof_index: int)`** — The spatial distribution of a load: `total` is split evenly across `node_ids` at local DOF `dof_index` -- the same simplified lumping convention used throughout this project's earlier scripts.
  - `.vector(n_dof, npn, total=1.0)`
- 🧱 **`class TimeHistoryLoad(pattern: LoadPattern, time_fn: Callable[[float], float])`** — An arbitrary time-varying load: spatial pattern held fixed, magnitude given by any callable time_fn(t) -> float.
  - `.force_at(t, n_dof, npn)`
- 🧱 **`class HarmonicLoad(pattern: LoadPattern, F0: float)`** — F(t) = F0 * e^{i\*Omega\*t}, magnitude/pattern only -- the frequency itself is supplied per-call to solve_harmonic()/ solve_frequency_sweep(), not stored here, since a sweep evaluates many frequencies against the same load.
  - `.force_vector(n_dof, npn)`
- 🧱 **`class PSDLoad(pattern: LoadPattern, freqs: np.ndarray, psd: np.ndarray)`** — A statistically-defined load: spatial pattern plus a one-sided input power spectral density S_input(f) sampled at `freqs` (Hz).
  - `.force_vector(n_dof, npn)` — Unit-magnitude pattern: solve_random_vibration() builds the transfer function H(f) from this and multiplies by psd itself, so the load magnitude here is always 1.0.

</details>

<a id="mod-boundary-py"></a>

#### 📦 `boundary.py`

Springs, elastic foundations and general linear constraints (equal displacements, ties, prescribed combinations). Normally used through `FESystem.add_spring`, `add_elastic_foundation`, `add_constraint` and `tie`; the functions here build and apply the matrices.

Import: `fea_engine.boundary`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`facets_on(system, nodes)`** — Element facets (edges in 2-D, faces in 3-D) all of whose nodes are in `nodes`.
- 🔧 **`spring_blocks(system, nodes, dofs, k)`** — [(global dof array, 1x1 matrix)] for grounded springs; `k` scalar or one value per selected node.
- 🔧 **`foundation_blocks(system, facets, dofs, k, thickness=1.0, quad_order=2)`** — [(global dofs, matrix)] for the Robin term `integral k u v` on each facet, one block per DOF.
- 🔧 **`reduce_constraints(rows, values, fixed_values, tol=1e-10)`** — Eliminate linear constraints `sum_j rows[i][j] u_j = values[i]`.

</details>

<a id="mod-facet-loads-py"></a>

#### 📦 `facet_loads.py`

Pressure and traction loads on element edges/faces by quadrature. Use it for distributed pressure instead of lumping forces onto nodes by hand.

Import: `fea_engine.facet_loads`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`list_facets(formulation)`** — Returns the list of (local_node_indices, family, natural_coord_ map) triples for every facet (edge for a 2-D parent, face for a 3-D solid parent) of `formulation`'s own type: the lookup a caller uses to turn one mesh element's own connectivity row into the correctly-ordered GLOBAL node-id tuples add_consistent_facet_ load()/consistent_facet_load_shares() expect: `conn[list(idx)]` for each `(idx, family, _)` entry below.
- 🔧 **`facet_family(parent_dim, n_facet_nodes)`** — Resolves a facet's own shape-function family from (parent_dim, facet-node count): e.g. (2, 3) is unambiguous as line3 (a 2-D parent's quadratic edge) even though 3 nodes ALSO describes tri3 (a 3-D parent's linear face); parent_dim disambiguates.
- 🔧 **`facet_quadrature(family, order=2)`** — Returns (points, weights) on the facet's own natural domain, weights already scaled to the SAME 'final, ready to multiply directly by the physical measure' convention gauss_product()/ tri_quadrature()'s own callers use (see mesh_transform.py's _reference_quadrature() for the identical pattern one level up): the tri weights are not barycentric-normalized; the 0.5 area factor is applied here, once.
- 🔧 **`consistent_facet_load_shares(parent_dim, facet_coords, traction, quad_order=2)`** — Returns an (n_facet_nodes,) array of consistent nodal load 'shares' for a uniform scalar traction/pressure MAGNITUDE over one facet, via real Gauss quadrature restricted to that facet: the generalization of FESystem.add_consistent_edge_load()'s own length-weighted 2-node formula to curved/quadratic edges and 3-D element faces (see this module's own docstring for the mechanics).
- 🔧 **`consistent_facet_mass(parent_dim, facet_coords, coefficient=1.0, quad_order=2)`** — (n_facet, n_facet) matrix `integral over the facet of c(x) N_a N_b`: the scalar building block of a Robin / elastic-foundation boundary term (`c` = foundation stiffness per area/length).

</details>

<a id="mod-coefficients-py"></a>

#### 📦 `coefficients.py`

Material, density and thickness that vary in space. Pass a `Coefficient` wherever `assemble_stiffness`, `assemble_mass` or `assemble_lumped_mass` take one constant value.

Import: `fea_engine.coefficients`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 9 functions</summary>

- 🧱 **`class Coefficient(fn=None, values=None, at='centroid')`** — A value (matrix or scalar) that depends on the element or on position.
  - `.gauss` *(property)* — True when the value is evaluated at every Gauss point instead of the element centroid.
  - `.element_value(i, coords)` — Piecewise-constant value for element `i` (position in its block) with node coords.
  - `.point_value(x)` — Value at the coordinates `x`.
- 🔧 **`by_position(fn, at='centroid')`** — Coefficient `fn(x) -> value` where `x` is the coordinate vector of the evaluation point.
- 🔧 **`by_element(values)`** — Coefficient with one value per element of a block, in connectivity order.
- 🔧 **`from_material(material_fn, builder, at='centroid')`** — Coefficient `builder(material_fn(x))`, e.g. `from_material(fn, D_plane_stress)`.
- 🔧 **`has_coefficient(*objs)`** — True when any argument (or any value of a dict argument) is a Coefficient.
- 🔧 **`check_supported(formulation, what)`** — Raise `NotImplementedError` if the element type cannot use Gauss-point coefficients.
- 🔧 **`quadrature(formulation, purpose='stiffness')`** — List of `(natural_point, weight)` with the simplex area/volume factor folded into the weight, so `sum(f * abs(detJ) * w)` is the element integral.
- 🔧 **`resolve_centroid(arg, i, coords)`** — Value of a possibly-Coefficient argument for element `i` (centroid / per-element mode).
- 🔧 **`stiffness(formulation, coords, D, kwargs, i, method='full')`** — Element stiffness when `D` and/or `kwargs['thickness']` may be Coefficients.
- 🔧 **`mass(formulation, coords, rho, kwargs, i, element_matrix, kind='mass')`** — Element (consistent or lumped) mass when `rho` and/or `thickness` may be Coefficients.

</details>

<a id="mod-damping-py"></a>

#### 📦 `damping.py`

Damping models for dynamics (Rayleigh C = alpha M + beta K, with calibration to a target damping ratio).

Import: `fea_engine.damping`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class RayleighDamping(alpha: float, beta: float)`** ★ — C = alpha\*M + beta\*K.
  - `RayleighDamping.calibrate(omega_i, omega_j, zeta)`
  - `.modal_ratio(omega)` — Resulting damping ratio at an arbitrary modal frequency omega (rad/s), for reporting/diagnostics.
- 🧱 **`class ModalDamping(zeta: float)`** ★ — A damping ratio (or array of ratios, one per retained mode) applied directly to the decoupled modal equations in solver.solve_modal_superposition(): no global C matrix is ever assembled for this path, since modal superposition doesn't need one.
- 🧱 **`class FieldDamping(coefficients: object)`** ★ — A field-wise ("per DOF-type") consistent viscous damping matrix, the damping model Georgiou 2005 actually uses (its Eqs. 1-3, 24, 35 apply ONE scalar D uniformly to every field: u1, u2, theta: NOT a Rayleigh alpha\*M+beta\*K model).
  - `.assemble(fesystem, **kwargs)` — Build and return the global field-damping matrix (same storage format: dense ndarray or scipy.sparse.lil_matrix: as fesystem's own K/M) by looping over fesystem._blocks and calling each block's own formulation.mass(elem_coords, block_coefficients, **kwargs), exactly like FESystem.

</details>

<a id="mod-mixed-assembly-py"></a>

#### 📦 `mixed_assembly.py`

Mixed-field assembly with independent interpolation order per field (for example displacement-pressure). Use it for incompressible or Stokes-like problems.

Import: `fea_engine.mixed_assembly`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🧱 **`class BlockDofLayout(field_sizes)`** — A named-field DOF layout: several fields, each with its own size, concatenated into one flat vector with a fixed field order.
  - `.slice(name)`
  - `.split(vec)`
  - `.cat(parts)`
  - `.zeros()`
  - `.block_slice_pair(name_row, name_col)`
- 🔧 **`check_bilinearity(form_fn, dim_a, dim_b, rng=None, atol=1e-08, rtol=1e-06)`** — `form_fn(a_vec, b_vec) -> float`, presumed to be a BILINEAR form (i.e. `form_fn(a, b) = a^T @ K_ab @ b` for some fixed matrix `K_ab`).
- 🔧 **`D_deviatoric_3d(mat)`** — The deviatoric-only part of `material.D_solid3d(mat)`: `D_dev = D_solid3d(mat) - kappa * (m @ m.T)`, `m = [1,1,1,0,0,0]`, `kappa = E/(3*(1-2*nu))`.
- 🔧 **`tet10_p1_mixed_element_blocks(elem_coords, D_dev, kappa)`** — (Kuu (30,30), Kup (30,4), Kpp (4,4)) for ONE straight-sided Tet10 element, via the SAME 4-point simplex quadrature `Tet10Solid3D.stiffness()` itself uses (`tet_quadrature_4pt()`): `Tet10Solid3D.B_matrix()` supplies `Bu`/`detJ` at each point; the pressure shape values `Np` are `Tet4Solid3D.shape_and_derivs()`'s own `N` output at the SAME natural coordinates (a pure function of natural coordinates only, so no separate geometry/Jacobian call is needed for the pressure field: its Jacobian is shared with the displacement field's own, both fields living on the identical physical tetrahedron).
- 🔧 **`build_pressure_dof_map(connectivity)`** — `connectivity`: `(n_elements, 10)` Tet10 global node-id array (columns 0-3 are corner nodes, per `Tet10Solid3D`'s own convention -- see that class's docstring).
- 🔧 **`assemble_mixed_tet10_p1(mesh, connectivity, mat, kappa=None, verify_bilinearity=True)`** — Global `(Kuu, Kup, Kpp)` for a Tet10 mesh, plus the `BlockDofLayout` and pressure-dof map a caller needs to apply BCs/interpret `p`.
- 🔧 **`solve_mixed_static(layout, Kuu, Kup, Kpp, F_u, fixed_u_dofs)`** — Bordered (saddle-point) direct solve of

</details>

<a id="mod-equation-ordering-py"></a>

#### 📦 `equation_ordering.py`

The order of the equations for sparse direct solution of stiffness matrices. Tries several orders on a small matrix with one row per node and keeps the one with the least work.

Import: `fea_engine.equation_ordering`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`choose_ordering(K, node=None, points=None, methods=("column", "minimum degree", "nested dissection"))`** ★ — `EquationOrdering` with the least estimated work. `FESystem.equation_ordering()` calls it for the free unknowns of a model.
- 🧱 **`class EquationOrdering`** ★ — `perm`, `name`, `fill`, `work`, `trials`.
  - `.factor(K)` — Factor a matrix with symmetric pattern; returns `solve(b)` with `solve.pivots` and `solve.entries`.
- 🔧 **`nested_dissection(G, points, leaf=60)`** ★ — Order of the nodes of a graph: halves first, the nodes between them last.
- 🔧 **`node_graph(K, node=None)`** ★ — Matrix with one row per node and the pattern of K.

</details>

<a id="mod-iterative-solvers-py"></a>

#### 📦 `iterative_solvers.py`

Conjugate gradient and preconditioners (Jacobi, SSOR, Gauss-Seidel style) for large SPD systems, in NumPy and torch forms.

Import: `fea_engine.iterative_solvers`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 20 functions</summary>

- 🔧 **`reverse_cuthill_mckee(A)`** ★ — Hand-written Cuthill-McKee ordering (each BFS level visited in ascending-degree order, standard George & Liu 1981 heuristic), reversed at the end: the "reverse" in RCM, which empirically reduces fill-in further than plain Cuthill-McKee for essentially free (see Cuthill & McKee 1969; George 1971 established the "reverse" improvement).
- 🔧 **`fill_in_count(A, natural=True)`** ★ — nnz of a sparse LU's combined L+U factors (diagonal counted once), via scipy.sparse.linalg.splu(): the fill-in metric fem_implementation_lessons.md cites (minimum-degree reordering "cuts factor fill by half" in the book's own numbers).
- 🔧 **`permuted_solve(A, b, perm=None)`** ★ — Solve A x = b via an explicit symmetric permutation A' = P A P^T, b' = P b, x = P^T x' -- perm=None computes RCM internally.
- 🔧 **`jacobi_preconditioner(A)`** ★ — M = diag(A).
- 🔧 **`ssor_preconditioner(A, omega=1.0)`** ★ — Symmetric SOR preconditioner (Saad, "Iterative Methods for Sparse Linear Systems," Ch. 4): for symmetric A = D + L + L^T, M = (D/omega + L) D^{-1} (D/omega + L^T) applied via one forward and one backward sparse triangular solve.
- 🔧 **`incomplete_cholesky0(A)`** ★ — IC(0): incomplete Cholesky restricted to A's OWN lower-triangle sparsity pattern -- no fill-in beyond what A already has (the "(0)" level of fill).
- 🔧 **`jacobi_preconditioner_torch(A, device='cpu', dtype=None)`** — Torch-native counterpart of jacobi_preconditioner() above.
- 🔧 **`ssor_preconditioner_torch(A, omega=1.0, device='cpu', dtype=None)`** — Torch-native counterpart of ssor_preconditioner() above.
- 🔧 **`preconditioned_cg(A, b, M=None, x0=None, tol=1e-08, maxiter=None, callback=None, backend='scipy', device='cpu')`** ★ — Hand-written preconditioned CG for SPD A (Hestenes & Stiefel 1952 recurrence: see fem_implementation_lessons.md's own summary of the book's Chapter 11: convergence tracks sqrt(cond(K)), not cond(K), which is CG's headline improvement over plain stationary iteration).
- 🔧 **`jacobi_solve(A, b, x0=None, tol=1e-08, maxiter=10000)`** ★
- 🔧 **`gauss_seidel_solve(A, b, x0=None, tol=1e-08, maxiter=10000)`** ★
- 🔧 **`sor_solve(A, b, omega=1.5, x0=None, tol=1e-08, maxiter=10000)`** ★
- 🔧 **`structured_quad_hierarchy(Lx, Ly, nx0, ny0, n_levels, x0=0.0, y0=0.0)`** ★ — Coarsest-first list of n_levels mesh.Mesh objects; level k has (nx0\*2**k, ny0\*2**k) Quad4 elements per direction.
- 🔧 **`node_prolongation_matrix(nx_coarse, ny_coarse)`** ★ — Sparse bilinear prolongation P, shape (n_fine_nodes, n_coarse_nodes), between a mesh.rectangle_mesh(nx_coarse,ny_coarse) grid and the mesh.rectangle_mesh(2\*nx_coarse, 2\*ny_coarse) grid covering the same (Lx, Ly): standard structured-grid multigrid stencil: a fine node coincident with a coarse node gets weight 1 (injection); a fine node at the midpoint of a coarse edge gets weight 1/2 from each of that edge's 2 coarse endpoints; a fine node at a coarse cell's center gets weight 1/4 from each of the 4 surrounding coarse corners.
- 🔧 **`dof_prolongation_matrix(P_node, dofs_per_node)`** ★ — Kronecker-expand a node-level prolongation matrix to DOF space (node-major numbering dof = dofs_per_node\*node + component, matching solver.FESystem's own global-DOF convention).
- 🔧 **`restrict_prolongation_to_free_dofs(P, free_fine, free_coarse)`** ★ — Restrict a full-DOF prolongation matrix to the free-DOF subspace at each level: valid whenever "free" is a consistent GEOMETRIC predicate applied independently at every level (e.g. "not on the fixed edge"), which is the only case this module's hierarchy-building helpers are meant to be used with.
- 🔧 **`galerkin_coarse_operator(A_fine, P)`** ★ — A_coarse = P^T A_fine P -- the Galerkin coarse-grid operator.
- 🔧 **`v_cycle(A_levels, P_levels, b, n_pre=2, n_post=2, smoother='gauss_seidel', omega=1.0)`** ★ — One recursive V-cycle correction for A_levels[-1] x = b.
- 🔧 **`multigrid_solve(A_levels, P_levels, b, tol=1e-08, maxiter=50, n_pre=2, n_post=2, smoother='gauss_seidel', omega=1.0)`** ★ — Standalone iterative solver built from repeated V-cycles: each outer iteration solves the RESIDUAL equation A e = r via one v_cycle() call and accumulates x += e: the standard "multigrid as a stationary iterative method" usage (as opposed to using a single V-cycle as a Krylov preconditioner, not implemented here).
- 🔧 **`grid_prolongation(fine_points, coarse_points)`** ★ — Linear interpolation from a regular grid of nodes to other points, one to three dimensions.
- 🧱 **`class MultigridPreconditioner(A, prolongations, sweeps=2)`** ★ — One V-cycle as preconditioner: `preconditioned_cg(A, b, M=MultigridPreconditioner(A, P))`. `.update(A)` takes a new matrix with the same meshes.

</details>

<a id="mod-batched-solve-py"></a>

#### 📦 `batched_solve.py`

Factorise a stiffness matrix once and solve for many load vectors. Use it for load-case sweeps and ROM snapshot generation. (Some functions use PyTorch, optional.)

Import: `fea_engine.batched_solve`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`solve_batched(K, B, backend='scipy', device='cpu')`** — Solve `K @ X[:, i] = B[:, i]` for every column `i` of `B`, factorizing `K` exactly ONCE regardless of how many columns `B` has.
- 🔧 **`solve_static_batched(fesystem, F_batch, backend=None)`** — `FESystem`-level convenience wrapper: solve `fesystem`'s already- assembled `K` against MANY external load vectors at once, applying the SAME fixed-dof boundary conditions (`fesystem.fixed_dofs`/ `free_dofs`) to every column, factorizing `Kff` exactly once instead of calling `fesystem.solve_static()` once per column.

</details>

<a id="mod-newton-options-py"></a>

#### 📦 `newton_options.py`

One options object for all nonlinear drivers. Fields left at `None` keep each driver's own default.

Import: `fea_engine.newton_options`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class NewtonOptions(tol: Optional[float]=None, max_iter: Optional[int]=None, du_tol: Optional[float]=None, energy_tol: Optional[float]=None, line_search: Optional[bool]=None, verbose: Optional[bool]=None, sparse_tangent: Optional[bool]=None, lu_ordering: Optional[str]=None, reuse_factorization: Optional[bool]=None)`** ★ — Shared Newton-iteration settings.
  - `.updated(**changes)` — Return a copy with some fields changed (the object itself is frozen).
  - `.as_kwargs(accepted=None)` — Non-`None` fields as a dict, optionally restricted to the names in `accepted`.
- 🔧 **`accepts_options(func)`** — Decorator: add a keyword-only `options=None` to a nonlinear driver.

</details>

<a id="grp-fea-nonlinear"></a>

### Nonlinear analysis

<a id="mod-nonlinear-solver-py"></a>

#### 📦 `nonlinear_solver.py`

Nonlinear static and transient drivers: load-stepping Newton, displacement control, arc-length (Crisfield), Koiter-Newton, Newmark-Newton, and contact formulations.

Import: `fea_engine.nonlinear_solver`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 11 functions</summary>

- 🔧 **`solve_contact_lagrange_static(fesystem, mat, contact_node, n_hat, g0, n_steps=10, tol=1e-10, max_iter=50, verbose=False, load_factors=None, **kwargs)`** — Lagrange-multiplier contact: EXACT (not approximate) enforcement of zero penetration at a single contact node, via one extra scalar unknown lambda (the contact reaction magnitude): the "extra equation in the global matrix" that distinguishes this from the penalty method (element.GapContactPenalty), which instead accepts a small, k_p-dependent penetration in exchange for staying inside the ordinary n_dof x n_dof system.
- 🔧 **`solve_contact_augmented_lagrange_static(fesystem, mat, contact_node, n_hat, g0, k_p, n_steps=10, tol=1e-10, max_iter=50, al_tol=1e-09, al_max_iter=30, verbose=False, load_factors=None, ...)`** — Augmented- Lagrangian contact enforcement: the third contact-enforcement option this module now offers, sitting alongside (never replacing) the pure penalty method (element.GapContactPenalty, added via fesystem.add_contact_element()) and the exact bordered-KKT pure Lagrange-multiplier method (solve_contact_lagrange_static() above).
- 🔧 **`solve_nonlinear_static(fesystem, mat, n_steps=10, tol=1e-08, max_iter=30, verbose=False, load_factors=None, du_tol=None, energy_tol=None, line_search=True, sparse_tangent=False, lu_ordering=None, reuse_factorization=False, **kwargs)`** — Load-controlled incremental Newton-Raphson. `sparse_tangent=True` uses a CSR tangent and SuperLU; `reuse_factorization=True` is modified Newton.
- 🔧 **`solve_nonlinear_displacement_control(fesystem, mat, control_dof, u_target_array, tol=1e-10, max_iter=50, verbose=False, du_tol=None, energy_tol=None, line_search=True, sparse_tangent=False, lu_ordering=None, **kwargs)`** — Prescribes u[control_dof] = u_target_array[i] at each step i (control_dof is treated as an extra support with a nonzero, changing prescribed value: it must NOT already be in fesystem.fixed_dofs), Newton-Raphson-solves for every other free DOF, and records the reaction force needed to hold control_dof at that value: reaction = F_int[control_dof] - fesystem.F[control_dof] (zero if no other external load acts directly on control_dof, the usual case: see nonlinear_solver module docstring / README for the potential-energy derivation dU/ddelta = P this reaction reduces to for the validated single-DOF truss benchmark).
- 🔧 **`solve_nonlinear_arc_length(fesystem, mat, delta_L, n_steps=50, tol=1e-08, max_iter=30, verbose=False, du_tol=None, energy_tol=None, line_search=True, sparse_tangent=False, lu_ordering=None, **kwargs)`** — Crisfield cylindrical arc-length continuation -- see the module docstring above for the method.
- 🔧 **`solve_nonlinear_koiter_newton(fesystem, mat, delta_L, n_steps=50, tol=1e-08, max_iter=30, predictor_tol=0.1, fd_rel=0.01, growth_factor=2.0, max_growth_iters=6, ...)`** — Single-branch path following. The predictor is a cubic Koiter expansion of the equilibrium path, used in place of the linear tangent predictor of `solve_nonlinear_arc_length`.
- 🔧 **`solve_nonlinear_koiter_newton_generic(fesystem, mat, delta_L, n_steps=50, tol=1e-08, max_iter=30, predictor_tol=0.1, fd_rel=0.01, growth_factor=2.0, max_growth_iters=6, ...)`** — Path-following solve. The correctors of this function do not use the `du_tol` or `energy_tol` tests, and they do not use a line search.
- 🔧 **`solve_nonlinear_static_koiter_newton(fesystem, mat, tol=1e-08, max_iter=30, max_expansions=20, predictor_tol=0.1, fd_rel=0.01, shrink_factor=0.5, max_shrink_iters=10, verbose=False, ...)`** — Koiter-Newton solve to the SINGLE prescribed target load F_ext = 1.0\*fesystem.F (same load-scale convention as solve_nonlinear_static()) -- NOT a path tracer like solve_nonlinear_koiter_newton() above.
- 🔧 **`solve_nonlinear_transient(fesystem, mat, load, T_total, dt, beta=0.25, gamma=0.5, u0=None, v0=None, tol=1e-08, max_iter=30, verbose=False, line_search=True, ..., sparse_tangent=False, lu_ordering=None, ...)`** — Newmark-beta implicit time integration for a GEOMETRICALLY (or materially) NONLINEAR structure -- see the module docstring above and docs/nonlinear_transient_dynamics_roadmap.md for the full design rationale.
- 🔧 **`solve_transient_explicit_nonlinear(fesystem, mat, load, T_total, dt, u0=None, v0=None, **kwargs)`** — Nonlinear generalization of FESystem.solve_transient_explicit(): the SAME central-difference recursion on a LUMPED (diagonal) mass matrix, with the linear Kff @ d term replaced everywhere by the current nonlinear internal-force vector fesystem.assemble_internal_force( u, mat, **kwargs)[free], evaluated at the CURRENT displacement d: exactly the substitution solve_nonlinear_transient() makes relative to solve_transient_implicit(), just applied to the explicit method instead of the implicit one.
- 🔧 **`solve_transient_displacement_control(fesystem, mat, control_dof, u_target_fn, T_total, dt, beta=0.25, gamma=0.5, u0=None, v0=None, v0_control=None, a0_control=None, tol=1e-08, ...)`** — Displacement-control transient driver (dynamic snap-through): the dynamic (Newmark-implicit) counterpart to solve_nonlinear_ displacement_control() above: exactly the same generalization solve_nonlinear_transient() already made for load-controlled solve_nonlinear_static(): keep the same physical control strategy (prescribe one DOF's motion directly, solve for equilibrium everywhere else and the reaction it takes), replace the static residual with the Newmark-implicit dynamic one.

</details>

<a id="mod-constraint-elimination-py"></a>
#### 📦 `constraint_elimination.py`

Linear constraints (`add_constraint`, `tie`) in nonlinear analysis by an elimination matrix `u = T q`; the object presents the `FESystem` interface in `q`, so the nonlinear drivers run on it unchanged. Homogeneous constraints and zero prescribed values only.

Import: `fea_engine.constraint_elimination`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class</summary>

- 🧱 **`class EliminatedSystem(fes)`** — View of an `FESystem` in the independent coordinates of its linear constraints (`T`, `independent_dofs`, `dependent_dofs`).
  - `.expand(q)`, `.reduce(u)` — full displacements `T q` (vector or (steps, n_q) history); independent entries of a full vector.
  - `.assemble_internal_force(q, mat, **kwargs)`, `.assemble_tangent_stiffness(q, mat, sparse=False, **kwargs)` — `T^T f(Tq)` and `T^T K T` (CSR with `sparse=True`).
  - `.commit_all_states(q, mat, **kwargs)`, `.update_iter_states(q, dq, mat, **kwargs)`, `.F` *(property)* — path-dependent element states and the reduced load `T^T F`.

</details>

<a id="mod-subcycling-py"></a>

#### 📦 `subcycling.py`

Mixed-time (subcycled) explicit integration, with a nodal partition. `solve_transient_explicit_subcycled` advances a set of FAST nodes (a refined region, a stiff interface layer) with a step `dt / m` and all other (SLOW) nodes with the step `dt`, synchronised every `dt`.

Import: `fea_engine.subcycling`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`element_masks(fes, fast_nodes)`** — `{block: bool array}`: True for the elements that touch at least one node of `fast_nodes`.
- 🔧 **`force_subset(fes, u, mat, masks, **kwargs)`** — Internal force of the elements selected by `masks` only (per-element loop, committed states passed).
- 🔧 **`commit_subset(fes, u, mat, masks, **kwargs)`** — Commit the path-dependent state of the selected elements at displacement `u`.
- 🔧 **`solve_transient_explicit_subcycled(fesystem, mat, load, T_total, dt, m, fast_nodes, u0=None, v0=None, **kwargs)`** ★ — Subcycled central-difference integration (see the module docstring).

</details>

<a id="grp-fea-contact"></a>

### Contact

<a id="mod-contact-solvers-py"></a>

#### 📦 `contact_solvers.py`

Exact frictionless contact with Lagrange multipliers on plain arrays: linear complementarity solvers, static problems (dense and sparse), nonlinear residuals and implicit dynamics. No element class needed. Convention: `K u = f + B^T lam`, `g = B u - c >= 0`, `lam >= 0`.

Import: `fea_engine.contact_solvers`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 9 functions</summary>

- 🧱 **`class ContactResult(u, lam, gap, iterations, converged, route=None, reason=None, message=None, suggestion=None, ...)`** ★ — u: displacements, lam: multipliers (contact forces), gap.
  - `.ok` *(property)* — Same as `converged`.
- 🔧 **`contact_complementarity_residual(lam, gap)`** ★ — Max violation of the three conditions: gap >= 0, lam >= 0, lam\*gap = 0 (a scalar, 0 = satisfied).
- 🔧 **`lcp_lemke(A, q, max_iter=None, tol=1e-12)`** ★ — Lemke's algorithm for w = A z + q, z >= 0, w >= 0, z.w = 0.
- 🔧 **`lcp_projected_gauss_seidel(A, q, max_iter=20000, tol=1e-10)`** ★ — Projected Gauss-Seidel for symmetric positive (semi)definite A with positive diagonal.
- 🔧 **`lcp_active_set(A, q, max_iter=100, tol=1e-12)`** ★ — Primal-dual active-set method for the LCP of a symmetric positive definite A (Hintermueller-Ito-Kunisch).
- 🔧 **`solve_lcp(A, q, method='active_set')`** ★ — Dispatch: 'active_set' (default), 'lemke' or 'pgs'.
- 🔧 **`solve_contact_static(K, f, B, c, method='active_set')`** ★ — Static unilateral contact K u = f + B^T lam, B u >= c, lam >= 0, complementarity.
- 🔧 **`solve_contact_static_sparse(K, f, B, c, route='auto', active0=None, fallback=False, max_iter=100, tol=1e-10, max_dense_bytes=1000000000.0)`** ★ — Static unilateral contact K u = f + B^T lam, B u - c >= 0, lam >= 0, lam . (B u - c) = 0 for a sparse symmetric positive definite K, without forming B K^-1 B^T (primal-dual active set, i.e. a semismooth Newton method).
- 🧱 **`class ContactDynamicsInfo(scheme)`** ★ — Extra output of `solve_contact_dynamics(..., return_info=True)`: scheme, ok (False when a contact solve failed), failed_step (1-based, None when ok), reason, message and suggestion of the failing solve, V (velocities, (n_steps + 1, n); None for the "two_step" scheme, which does not carry velocities) and iterations (the sparse solver's iteration count per step, empty for the dense LCP routes).
- 🔧 **`solve_contact_dynamics(M, K, force, B, c, h, n_steps, u0=None, v0=None, ...)`** ★ — Implicit unilateral-contact dynamics M u'' + K u = f(t) + B^T lam, B u >= c, lam >= 0, lam . (B u - c) = 0.
- 🔧 **`solve_contact_newton(residual, tangent, B, c, u0, tol=1e-10, max_iter=50, method='active_set')`** ★ — Nonlinear internal force with unilateral constraints, by sequential linearisation: at iterate u_k solve K_t du = -R(u_k) + B^T lam, B (u_k + du) >= c, lam >= 0 (a linear contact problem, via the LCP route), then u_{k+1} = u_k + du. `residual(u)` returns R(u) = f_int(u) - f_ext, `tangent(u)` its Jacobian.

</details>

<a id="mod-contact-batch-py"></a>
#### 📦 `contact_batch.py`

Penalty contact for all pairs at once: `ContactSet2D` (node to segment, same law as one `NodeToSegmentContact2D` per pair) and `ContactSet3D` (node to triangle, `NodeToSurfaceContact3D`), with KD-tree broad-phase searches that return the same pairs as `find_contact_pairs_2d` / `_3d`. Optional smoothing (and, in 3-D, nearest-candidate selection) is off by default and named in `describe()`. Register with `FESystem.add_contact_set`. Frictionless, stateless, fixed pair list.

Import: `fea_engine.contact_batch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`candidate_pairs_3d(node_coords, slave_node_ids, master_triangles, search_radius)`** — KD-tree broad phase; same pairs and order as `find_contact_pairs_3d`.
- 🔧 **`closest_point_on_triangles(p, a, b, c)`** — Array form of `closest_point_on_triangle_3d` (same region precedence); returns weights and points.
- 🧱 **`class ContactSet3D(pairs, k_p, smoothing_length=0.0, consistent_tangent=True, nearest_only=False)`** — Many 3-D node-to-triangle penalty pairs in array form; same methods as `ContactSet2D` (`from_search`, `gaps`, `active`, `pair_forces`, `pair_tangents`, `internal_force`, `tangent_entries`, `describe`).
  - `.n_pairs` *(property)* — Number of contact pairs.
- 🔧 **`candidate_pairs_2d(node_coords, slave_node_ids, master_segments, search_radius)`** — KD-tree broad phase; same pairs and order as `find_contact_pairs_2d`.
- 🧱 **`class ContactSet2D(pairs, k_p, smoothing_length=0.0)`** — Many 2-D node-to-segment penalty pairs evaluated in array form.
  - `ContactSet2D.from_search(node_coords, slave_node_ids, master_segments, search_radius, k_p, smoothing_length=0.0)`
  - `.gaps(nodes, u)`, `.active(nodes, u)` — penetration of each pair; pairs with `delta > 0`.
  - `.pair_forces(nodes, u)`, `.pair_tangents(nodes, u)` — (n, 6) forces and (n, 6, 6) central-difference tangents.
  - `.internal_force(nodes, u, n_dof)`, `.tangent_entries(nodes, u)` — global force vector and COO triplets.
  - `.describe()` — the law in words (names the smoothing when it is on).
  - `.n_pairs` *(property)* — Number of contact pairs.

</details>

<a id="mod-contact-hertz-py"></a>

#### 📦 `contact_hertz.py`

Closed-form 2-D (line) Hertz cylinder and Johnson wedge contact, plus an exact Signorini indent of a plane-strain Quad4 block. The punch indent is prescribed; the line-load `P` is read from the reactions; `a` and `p(x)` are compared with theory at that `P`. Gallery: `fea_17_hertz_line_contact.py`.

Import: `fea_engine.contact_hertz`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 11 functions</summary>

- 🔧 **`e_star(E, nu, plane_strain=True)`** ★ — `E/(1-ν²)` in plane strain, else `E`.
- 🔧 **`hertz_line_half_width(P, R, Estar)`**, **`hertz_line_peak(P, a)`**, **`hertz_line_pressure(x, P, R, Estar)`** ★ — Johnson cylinder: `a = √(4PR/(πE*))`, `p₀ = 2P/(πa)`, `p = p₀√(1-(x/a)²)`.
- 🔧 **`wedge_load_from_a(a, theta, Estar)`**, **`wedge_half_width(P, theta, Estar)`**, **`wedge_pressure(x, a, theta, Estar)`** ★ — Small-slope wedge `p = (E* tanθ / π) arccosh(a/|x|)`.
- 🔧 **`halfspace_block_mesh(W, H, nx=32, ny=16, ...)`** — Graded Quad4 block, fine at `x=0` and `y=H`.
- 🔧 **`indent_profile(mesh, profile, delta, *, E, nu, ...)`** ★ — Exact LCP against a rigid clearance `profile(x)`.
- 🔧 **`indent_hertz_cylinder(R, delta, ...)`**, **`indent_wedge(theta, delta, ...)`** ★ — Parabola `x²/(2R)` or `|x| tanθ`.
- 🧱 **`class IndentResult`** ★ — `P` (full line-load), `a_fe`, `pressure`, `lam`, `U`, `n_active`.

</details>

<a id="mod-mortar-py"></a>

#### 📦 `mortar.py`

Tie two independently meshed 2-D bodies along a straight interface where the nodes do not match (dual mortar method).

Import: `fea_engine.mortar`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🔧 **`dual_mortar_operator(slave_coords, master_coords, tol=1e-09)`** ★ — Dual mortar operator for two node lists on a common straight line.
- 🧱 **`class MortarTie2D(slave_nodes, master_nodes, node_coords, n_dof_total, dofs_per_node=2, tol=1e-09)`** ★ — Tied mortar coupling of a slave interface to a master interface inside a model with `n_dof_total` DOFs.
  - `.transformation()` — Sparse T with u = T u_independent (independent = every DOF except the slave interface DOFs).
  - `.condense(K, f)` — (T^T K T, T^T f): the condensed stiffness (sparse) and load.
  - `.expand(u_independent)` — Full displacement vector from the independent unknowns.
  - `.tie_residual(u)` — Weak tie violation u_slave - P u_master on the interface (zero for any u in the range of T).
  - `.normal_gap_constraints(normal, initial_gap)` — Weighted normal-gap constraints of UNILATERAL contact on this interface, in the form `contact_solvers.solve_contact_static(K, f, B, c)` takes (B u >= c, K u = f + B^T lam, lam >= 0).

</details>

<a id="grp-fea-results"></a>

### Results, checks and visualization

<a id="mod-postprocess-py"></a>

#### 📦 `postprocess.py`

Result post-processing: stresses, strains, reactions and derived field quantities from a displacement solution.

Import: `fea_engine.postprocess`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`modal_participation_factors(mode_shapes_free, Mff, influence_vector)`** — L_i = phi_i^T M r, where r is the spatial 'influence vector' (e.g. a unit vector in the excited DOF direction for base excitation, or a load pattern for a distributed force).
- 🔧 **`effective_modal_mass(mode_shapes_free, Mff, influence_vector)`** — Effective modal mass per retained mode: how much of the total excited mass each mode captures.
- 🔧 **`variance_from_psd(freqs, S)`** — Response variance (= RMS^2) from a one-sided PSD via trapezoidal integration over frequency (Hz).
- 🔧 **`rms_from_psd(freqs, S)`**

</details>

<a id="mod-recovery-py"></a>

#### 📦 `recovery.py`

Strain, stress, von Mises stress and support reactions as named fields. Normally used through `FESystem.stress(U)`, `.strain(U)`, `.von_mises(U)` and `.reactions(U)`.

Import: `fea_engine.recovery`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🔧 **`stress_tensor(system, U, D=None, device='cpu', at='nodes')`** — Differentiable stress as a torch tensor `(n_nodes, ncomp)` (`at="elements"`.
- 🔧 **`von_mises_tensor(system, U, D=None, device='cpu', plane='stress', nu=None, at='nodes')`** — Differentiable von Mises stress as a torch tensor; see `stress_tensor`.
- 🔧 **`stress(system, U, D=None, at='nodes', vectorized=True, backend='numpy', device='cpu')`** — Stress components; see the module docstring.
- 🔧 **`strain(system, U, at='nodes', vectorized=True, backend='numpy', device='cpu')`** — Strain components (engineering shear), same layout as `stress`.
- 🔧 **`von_mises(system, U, D=None, plane='stress', nu=None, at='nodes', vectorized=True, backend='numpy', device='cpu')`** — Von Mises equivalent stress. 2-D: `plane="stress"` (default) or `"strain"` (needs `nu`).
- 🔧 **`reactions(system, U=None)`** — Support reactions `R = K U - F` at the constrained DOFs (zero elsewhere) as an FEField.

</details>

<a id="mod-fields-py"></a>

#### 📦 `fields.py`

`FEField`: the solution vector the solvers return. It behaves like a NumPy array but knows its degrees of freedom, so you can ask for `U.component("uy", nodes="tip")` instead of computing indices.

Import: `fea_engine.fields`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class FEField()`** ★ (extends `np.ndarray`) — ndarray of nodal DOF values with names.
  - `.dof_names` *(property)* — Per-node DOF names in local order, e.g. ('ux', 'uy') (None if unknown).
  - `.is_nodal` *(property)* — True while the array still has the full (n_nodes * dofs_per_node) leading length.
  - `.nodal` *(property)* — Plain ndarray view with shape (n_nodes, dofs_per_node[, n_columns]).
  - `.component(name, nodes=None)` — Values of one DOF (by name such as 'uy', alias, 'x'/'y'/'z' shorthand, or integer index).
  - `.at(nodes)` — All DOFs at the given nodes: shape (n_selected, dofs_per_node[, n_columns]).
  - `.magnitude(nodes=None)` — Euclidean norm of the TRANSLATIONAL DOFs at each node (rotations excluded).
  - `.to_dataframe(column=0)` — pandas DataFrame with one row per node: node id, coordinates (if a mesh is attached) and one column per DOF name.
  - `.unit_of(component)` — Unit label of one DOF: the field's length unit for translations, `"rad"` for rotations, None when the field is unlabelled.
  - `.plot(component=None, mode=0, ax=None, deform=False, scale=1.0, cmap='viridis', colorbar=True, show_mesh=False, title=None)` — Plot one nodal quantity on the attached mesh and return the Matplotlib axes.

</details>

<a id="mod-series-py"></a>

#### 📦 `series.py`

`FieldSeries`: one container for load, time and mode histories, with access by step, node set and component.

Import: `fea_engine.series`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class FieldSeries(data, template, steps=None, step_name='step', step_unit=None, label=None)`** ★ — An ordered sequence of `FEField` snapshots with a step coordinate.
  - `.first` *(property)* — First step as an `FEField`.
  - `.last` *(property)* — Last step as an `FEField`.
  - `.dof_names` *(property)* — Names of the degrees of freedom per node.
  - `.units` *(property)* — Unit label of the displacements.
  - `.index_of(value, tol=None)` — Index of the step closest to `value`.
  - `.at(value, tol=None)` — The `FEField` of the step nearest to `value` (see `index_of`).
  - `.component(name, nodes=None)` — Values of one DOF at the selected nodes for every step: shape (n_steps, n_nodes_selected).
  - `.magnitude(nodes=None)` — Translation magnitude per step and node: shape (n_steps, n_nodes_selected).
  - `.history(name, node, reduce=None)` — One curve against the steps: shape (n_steps,).
  - `.peak(name, nodes=None)` — Maximum absolute value over all steps, per node: shape (n_nodes_selected,).
  - `.to_array(layout='steps_first')` — Plain ndarray of the whole series.
  - `.to_dataframe(component, nodes=None)` — pandas DataFrame indexed by the steps, one column per selected node (`node<id>`).
  - `.plot_history(component, nodes=None, ax=None, reduce=None, title=None)` — Plot component-vs-step curves and return the Matplotlib axes: one line per selected node, or a single line when `reduce` is given (see `history`).

</details>

<a id="mod-units-py"></a>

#### 📦 `units.py`

Unit labels for results, plots and tables. Labels only: nothing is converted.

Import: `fea_engine.units`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🧱 **`class UnitSystem(length: str='m', force: str='N', mass: str='kg', time: str='s', stress: str='')`** — A consistent set of unit labels.
  - `.density` *(property)* — Label of mass per volume.
  - `.frequency` *(property)* — `Hz`, or one over the time unit.
  - `.unit_of(quantity)` — Label for a named quantity: length, displacement, force, mass, time, stress, modulus, density, frequency, rotation (`"rad"`).
- 🔧 **`resolve(units)`** — None, a UnitSystem, or a preset name ('SI', 'MM_N_TONNE') -> UnitSystem or None.
- 🔧 **`check_consistent(*labelled, who='check_consistent')`** — Raise ValueError if two objects that carry a `units` attribute disagree.

</details>

<a id="mod-export-py"></a>

#### 📦 `export.py`

Write meshes and results for ParaView or VisIt (`.vtu`, and `.pvd` for series). Needs only NumPy.

Import: `fea_engine.export`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`write_vtu(path, fields=None, mesh=None, point_data=None, cell_data=None, high_order='linear', binary=False)`** — Write a mesh plus results to a VTK XML unstructured-grid file (open it in ParaView).
- 🔧 **`write_series(basename, series, mesh=None, extra=None, high_order='linear', binary=False)`** — Write a `FieldSeries` as `<basename>_0000.vtu` ... plus `<basename>.pvd` (ParaView time series).

</details>

<a id="mod-convergence-py"></a>

#### 📦 `convergence.py`

Mesh-convergence studies: run a function at several resolutions and get the errors and the observed order.

Import: `fea_engine.convergence`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`pairwise_orders(h, errors)`** — Observed order between consecutive levels.
- 🔧 **`observed_order(h, errors)`** — Least-squares slope of `log(error)` against `log(h)`.
- 🔧 **`richardson(h1, u1, h2, u2, order)`** — Extrapolate to `h -> 0` from two levels assuming `u(h) = u0 + c h^order`.
- 🧱 **`class ConvergenceStudy(resolutions: np.ndarray, h: np.ndarray, values: np.ndarray, errors: np.ndarray, orders: np.ndarray=field(default=None), order: float=float('nan'), reference: float=float('nan'))`** — Result of `run_study`: errors, pairwise orders and fitted order; `print` shows a table.
- 🔧 **`run_study(fn, resolutions, exact=None, h_of=None)`** — Evaluate `fn(resolution)` on each resolution and return a `ConvergenceStudy`.
- 🔧 **`three_mesh_estimate(h, values)`** — Order and limit from three meshes without a known solution; refuses values that do not approach a limit steadily.
- 🔧 **`manufactured_body_force(u, D, x, step=1e-2)`** — Body force that makes a chosen displacement field an exact solution (method of manufactured solutions), 2-D and 3-D.
- 🔧 **`body_load(mesh, element, force, thickness=1.0, order=None)`** — Consistent nodal forces of a body force, for quadrilaterals and bricks.

</details>

<a id="mod-visualization-pyvista-plot-py"></a>

#### 📦 `visualization/pyvista_plot.py`

3-D visualization of meshes and FE results with PyVista (optional dependency, `pip install fea_engine[viz]`). Supports line2, tri3, quad4, tet4, hex8, tri6, quad8, tet10 and hex20 cells; fea_engine's node ordering for them is the VTK ordering. Pass an `FESystem` or `formulation=` so beams, plates and shells map named translational DOFs.

Import: `fea_engine.visualization.pyvista_plot`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 9 functions</summary>

- 🔧 **`to_pyvista(mesh, point_data=None, cell_data=None, formulation=None)`** — Convert a `Mesh` / `MultiBlockMesh` / `FESystem` to a `pyvista.UnstructuredGrid`. Arrays registered on the mesh are attached; `point_data` / `cell_data` (dicts name -> array) are added on top.
- 🔧 **`displacement_vectors(mesh, U, formulation=None)`** — Nodal translations as an `(n_nodes, 3)` array. Without a formulation, the first `mesh.dim` DOFs are used; with one, named translational DOFs (`uy`, `w`, `ux,uy,uz`) are mapped onto (x, y, z).
- 🔧 **`add_displacement(grid, U, dim=None, name='displacement', formulation=None)`** — Attach the nodal displacement vector and its norm (`name + "_magnitude"`) to `grid` in place.
- 🔧 **`deformed_grid(mesh, U, scale=1.0, formulation=None)`** — The grid with node positions moved by `scale * displacement`.
- 🔧 **`plot_mesh(mesh, ...)`** — Undeformed mesh, no scalar field. Line meshes are drawn as tubes.
- 🔧 **`plot_field(mesh, field, U=None, component=None, scale=0.0, cmap='turbo', show_edges=True, edge_color='black', clim=None, title=None, scalar_bar_title=None, window_size=(900, 650), screenshot=None, show=True, off_screen=None, formulation=None, plotter=None, as_tubes=None)`** — Colour-contour plot of a nodal or element field, optionally on the deformed mesh. Returns the `pyvista.Plotter`.
- 🔧 **`plot_deformed(mesh, U, scale='auto', field='displacement', ...)`** — Deformed shape coloured by a field (default displacement magnitude; `None` for a plain grey mesh), with the undeformed mesh as a wire outline. Returns the `pyvista.Plotter`.
- 🔧 **`save_vtk(mesh, path, U=None, point_data=None, cell_data=None, formulation=None)`** — Write the mesh (+ displacement and extra arrays) to a `.vtu`/`.vtk` file that ParaView opens. Returns the grid.
- 🔧 **`set_off_screen(flag=True)`** — Render without opening a window for every later plot (`pyvista.OFF_SCREEN`).

</details>

<a id="mod-visualization-pyvista-glyphs-py"></a>

#### 📦 `visualization/pyvista_glyphs.py`

Loads, supports and reactions on an `FESystem` with PyVista (optional, `pip install fea_engine[viz]`). Translational DOFs are mapped the same way as `displacement_vectors`.

Import: `fea_engine.visualization.pyvista_glyphs`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 8 functions</summary>

- 🔧 **`constrained_node_ids(sys)`** — Sorted node ids that have at least one constrained DOF.
- 🔧 **`nodal_force_vectors(sys)`** — Translational part of `sys.F` as `(n_nodes, 3)`.
- 🔧 **`nodal_reaction_vectors(sys, U=None)`** — Translational support reactions as `(n_nodes, 3)`.
- 🔧 **`plot_vectors(mesh, vectors, ...)`** — Arrows at nodes.
- 🔧 **`plot_supports(sys, ...)`** — Constrained nodes as spheres.
- 🔧 **`plot_loads(sys, ...)`** — Applied translational loads as arrows.
- 🔧 **`plot_reactions(sys, U=None, ...)`** — Translational support reactions as arrows.
- 🔧 **`plot_model(sys, U=None, field=None, scale=0.0, ...)`** — Mesh (optionally deformed and coloured) with supports, loads and optional reactions.

</details>

<a id="mod-visualization-pyvista-probes-py"></a>

#### 📦 `visualization/pyvista_probes.py`

Sample a field along a line, and extract iso-surfaces, with PyVista (optional, `pip install fea_engine[viz]`).

Import: `fea_engine.visualization.pyvista_probes`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`sample_over_line(mesh, field, point_a, point_b, n_samples=200, ...)`** — Points, arc length and sampled values along a segment. A probe of nodal `x` on a box recovers `x`.
- 🔧 **`plot_over_line(mesh, field, point_a, point_b, ...)`** — Matplotlib plot of `sample_over_line`. Returns `(fig, ax, data)`.
- 🔧 **`contour_field(mesh, field, values, ...)`** — Iso-surfaces (3-D) or iso-lines (2-D) of `field` at `values`.
- 🔧 **`plot_isosurface(mesh, field, values, ...)`** — Plot iso-surfaces with the mesh outline for context.

</details>

<a id="mod-visualization-pyvista-sections-py"></a>

#### 📦 `visualization/pyvista_sections.py`

Slices, clips and thresholds of 3-D meshes with PyVista (optional, `pip install fea_engine[viz]`), for looking inside a solid.

Import: `fea_engine.visualization.pyvista_sections`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🔧 **`slice_field(mesh, field, normal='x', origin=None, U=None, scale=0.0, component=None)`** — The cut surface (`pyvista.PolyData`) where the plane through `origin` with `normal` meets the mesh, with the field attached under its title (e.g. `"von Mises stress (von_mises)"`).
- 🔧 **`clip_field(mesh, field, normal='x', origin=None, invert=True, U=None, scale=0.0, component=None)`** — The part of the mesh on one side of the plane, as an `UnstructuredGrid`.
- 🔧 **`threshold_field(mesh, field, value, U=None, scale=0.0, component=None, all_scalars=True)`** — The cells whose field lies in `value = (lo, hi)` (either bound may be `None`).
- 🔧 **`plot_slice(mesh, field, normal='x', origin=None, n_slices=1, U=None, scale=0.0, component=None, cmap='turbo', clim=None, show_edges=False, show_mesh=True, title=None, window_size=(900, 650), screenshot=None, show=True, off_screen=None)`** — Plot one slice (`origin`) or `n_slices` parallel slices evenly spaced across the mesh along `normal`, coloured by `field` on shared colour limits (default: the field's range over the whole mesh, so a slice shows where it sits in the global range).
- 🔧 **`plot_clipped(mesh, field, normal='x', origin=None, invert=True, U=None, scale=0.0, component=None, cmap='turbo', clim=None, show_edges=True, title=None, window_size=(900, 650), screenshot=None, show=True, off_screen=None)`** — Plot the part of the mesh on one side of a plane (the cut face shows the interior field).
- 🔧 **`plot_threshold(mesh, field, value, U=None, scale=0.0, component=None, cmap='turbo', clim=None, show_edges=True, title=None, window_size=(900, 650), screenshot=None, show=True, off_screen=None, all_scalars=True)`** — Plot only the cells whose field lies in `value = (lo, hi)` (for example the highly stressed region), with the whole mesh as an outline for context.

</details>

<a id="mod-visualization-pyvista-animation-py"></a>

#### 📦 `visualization/pyvista_animation.py`

GIF/MP4 animations of time histories, load paths and mode shapes with PyVista (optional, `pip install fea_engine[viz]`, which includes `imageio` for GIF output). Colour limits and displacement scale are fixed over all frames.

Import: `fea_engine.visualization.pyvista_animation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`animate_history(mesh, U_hist, path, times=None, field='displacement', component=None, scale='auto', fps=15, frames=None, n_frames=None, clim='global', cmap='turbo', show_edges=True, show_undeformed=True, title=None, window_size=(900, 600), loop=0)`** — Animate the rows of `U_hist` (n_steps, n_dof) to `path` (.gif or .mp4).
- 🔧 **`animate_mode(mesh, mode_shape, path, n_frames=24, n_cycles=1, field='displacement', component=None, scale='auto', fps=15, freq=None, clim='global', cmap='turbo', show_edges=True, show_undeformed=True, window_size=(900, 600), loop=0)`** — Animate a mode shape (n_dof,) oscillating through `n_cycles` periods of `n_frames` frames each (see `mode_history`).
- 🔧 **`mode_history(mode_shape, n_frames=24, n_cycles=1)`** — `(n_frames * n_cycles, n_dof)` array `phi * sin(2 pi k / n_frames)`: one full period every `n_frames` rows, last row one step short of a repeat of the first, so the loop is seamless.

</details>

<a id="mod-visualization-pyvista-comparison-py"></a>

#### 📦 `visualization/pyvista_comparison.py`

Full-order versus reduced-order side-by-side plots with PyVista (optional, `pip install fea_engine[viz]`): full field, reduced field and pointwise error, with relative L2 / max error metrics.

Import: `fea_engine.visualization.pyvista_comparison`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`compare_fields(mesh, U_full, U_rom, field='displacement', component=None, scale='auto', cmap='turbo', err_cmap='magma', clim=None, show_edges=False, labels=('full-order', 'reduced-order', 'error'), title=None, window_size=(1500, 520), screenshot=None, show=True, off_screen=None, formulation=None)`** — Three linked panels: full-order field, reduced-order field, pointwise error.
- 🔧 **`field_error(mesh, U_full, U_rom, field='displacement', component=None, formulation=None)`** — The three arrays plotted by `compare_fields` and the metrics dict, without any plotting.

</details>

<a id="grp-fea-fracture"></a>

### Fracture and interfaces

<a id="mod-fracture-py"></a>

#### 📦 `fracture.py`

Fracture parameters from a 2-D linear-elastic finite-element solution (Quad4, Quad8, Tri3 or Tri6, plane stress or strain, crack modelled as a slit with distinct face nodes, traction-free faces). Not for 3-D fronts, curved cracks, graded or nonlinear materials or pressurised faces.

Import: `fea_engine.fracture`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 10 functions</summary>

- 🧱 **`class FractureResult()`** ★ — Fracture parameters from one ring pair.
  - `.kink(criterion='mts')` — Predicted kink angle and equivalent K for this result's K_I and K_II (see `crack_direction`).
  - `.biaxiality(a)` — Biaxiality ratio beta = T sqrt(pi a) / K_I for a crack length (or half-length) `a`.
  - 🏷️ `.consistency` *(property)* — Relative difference between J (domain integral) and J_from_K.
- 🧱 **`class TipGeometry()`** ★ — Local crack geometry at a tip: `angle` (radians, direction ahead of the tip), signed `curvature` (1 / length; positive when the crack bends counter-clockwise going towards the tip) and the number of face points used.
- 🧱 **`class KinkResult()`** ★ — Predicted crack kink: `angle` in radians, counter-clockwise from the current crack direction (negative for a positive K_II), and `K_eq`, the equivalent stress intensity factor that is compared with the mode I toughness.
  - 🏷️ `.degrees` *(property)*
  - `.global_direction(crack_angle)` — Direction of the new crack segment in the global frame (radians), given the current crack direction.
- 🔧 **`to_quadratic_mesh(nodes, elements)`** ★ — Add mid-edge nodes to a Quad4 or Tri3 mesh: returns (nodes, elements) of Quad8 or Tri6 elements.
- 🔧 **`crack_face_edges(nodes, elements, tip, angle=0.0, tol=None)`** ★ — Element edges lying on the (straight) crack faces behind the tip.
- 🔧 **`crack_face_pressure_load(nodes, elements, tip, pressure, angle=0.0, tol=None)`** ★ — Consistent nodal force vector (2 n_nodes) for a pressure that opens the crack faces behind `tip`.
- 🔧 **`thermal_initial_strain(alpha, dT, nu=0.0, plane_strain=False)`** ★ — Nodal in-plane thermal strain (n, 3) for a temperature change `dT` (array, one value per node) and expansion coefficient `alpha`: alpha dT (1 + nu) in plane strain (out-of-plane strain held at zero), alpha dT in plane stress, no shear.
- 🔧 **`crack_tip_geometry(nodes, elements, tip, radius, angle0=None)`** ★ — Tangent direction and curvature of the crack at `tip` from the free (crack-face) edges within `radius`.
- 🔧 **`fracture_parameters(nodes, elements, U, tip, *, E, nu, angle=0.0, plane_strain=False, r_inner, r_outer, face_pressure=None, max_curvature_ratio=0.15, initial_strain=None, ...)`** ★ — J, K_I and K_II for one ring pair by the domain and interaction integrals.
- 🔧 **`crack_direction(K_I, K_II, criterion='mts')`** ★ — Kink angle of a growing crack from the stress intensity factors at its tip.
- 🔧 **`fracture_rings(nodes, elements, U, tip, radii, **kwargs)`** ★ — `fracture_parameters` for several (r_inner, r_outer) pairs.
- 🔧 **`ring_spread(results, name='K_I')`** ★ — Relative range (max - min) / |mean| of a result field over a list of ring results.
- 🔧 **`slit_rectangle_mesh(x0, x1, y0, y1, nx, ny, crack_x, crack_y=None)`** ★ — Quad4 mesh of the rectangle [x0, x1] x [y0, y1] with a straight horizontal crack modelled as a slit.

</details>

<a id="mod-cracking-py"></a>

#### 📦 `cracking.py`

Strength and toughness for any material of `viscoplasticity.py` (crack band). How to use it: [User Guide](USER_GUIDE.md#s-17i). Also in `fea_engine`.

Import: `fea_engine.cracking`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class CrackingMaterial(base, strength, toughness, alpha=0.13, viscosity=0.0)`** ★ — `base`: `GlassyPolymerMaterial`, `ViscoplasticMaterial`, `Material` or 6x6 stiffness.
  - 🏷️ `.C` *(property)*
  - 🏷️ `.nu` *(property)*
  - `.sized(size)` — Copy for points with the given element `size` (length).
  - `.virgin(N)` — State: that of the base material, `k`, share of the stress still carried, distance to the limit, strain.
  - `.update(eps, state, dt)` — Implicit step: `(sigma, tangent, new_state)` for total strains `eps (N, 6)`.

</details>

<a id="mod-interface-insertion-py"></a>

#### 📦 `interface_insertion.py`

Insertion of zero-thickness cohesive interfaces into a 2-D mesh. Part 1, `insert_interfaces`: duplicate nodes along chosen internal edges and create `Cohesive2D` connectivity (`[minus a, minus b, plus a, plus b]`, tangent a -> b, normal = tangent rotated +90 degrees, the plus side on the normal side).

Import: `fea_engine.interface_insertion`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🧱 **`class InsertionResult()`** ★
  - `.to_multiblock(bulk='bulk', interface='if')` — `MultiBlockMesh` with a bulk block and an interface block (empty interface block is omitted).
  - `.expand(vector, npn=2)` — Copy a nodal vector (n_old * npn,) onto the new nodes (every copy inherits its parent's value).
- 🧱 **`class AdaptiveInterfaceInserter(nodes, elements, candidates, sigma_n, sigma_s, edge_traction_fn, npn=2)`** ★ — Extrinsic insertion during a run (see the module docstring).
  - `.criterion(u)`
  - `.check(u)`
  - `.insert(u, v, passed)`
- 🔧 **`interior_edges(elements)`** ★ — Dictionary `{(a, b): [element, ...]}` of the edges (sorted node pairs) shared by exactly two elements.
- 🔧 **`insert_interfaces(nodes, elements, edges='all')`** ★ — Insert cohesive interfaces (see the module docstring).

</details>

<a id="mod-delamination-py"></a>

#### 📦 `delamination.py`

Cohesive-element DCB models, with beam-theory compliance, energy release rate and critical load for DCB and ENF specimens. For load curves of real tests see `phase_field_specimens.py`.

Import: `fea_engine.delamination`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 10 functions</summary>

- 🔧 **`dcb_compliance(a, E, h, B=1.0)`** — Opening-displacement compliance (total opening / load) of a DCB with arm thickness h.
- 🔧 **`dcb_energy_release_rate(P, a, E, h, B=1.0)`**
- 🔧 **`dcb_critical_load(G_c, a, E, h, B=1.0)`**
- 🔧 **`enf_compliance(a, L, E, h, B=1.0)`** — Mid-span deflection / load of an ENF specimen (total thickness 2h, half span L, crack length a).
- 🔧 **`enf_energy_release_rate(P, a, E, h, B=1.0)`**
- 🔧 **`enf_critical_load(G_c, a, E, h, B=1.0)`**
- 🔧 **`dcb_model(length=50.0, h=1.5, a0=25.0, n_x=100, n_y=3, E=135000.0, nu=0.0, G_Ic=0.28, t_n=60.0, ...)`** — DCB: arms clamped at x = length; the pre-crack-face nodes at x = 0 are the loaded nodes.
- 🔧 **`graded_x(length, a0, h_fine, front=5.0, reach=35.0, n_coarse_left=4, h_coarse_right=3.0)`** — x coordinates: coarse up to `a0 - front`, uniform `h_fine` on `[a0 - front, a0 + reach]` (`a0` is a node), coarse again to `length`.
- 🔧 **`run_dcb(fes, mat, info, openings, tol=1e-06, max_iter=40, **kwargs)`** — Opening-controlled DCB: prescribes `u_top = -u_bottom = opening / 2` through a linear constraint and returns `(U, P)` with the displacement history in the constraint-reduced coordinates (use the returned `es.expand`): here `(es, U_full, P)`: the eliminated system, full-vector displacement history and the load P per unit width.
- 🔧 **`cohesive_zone_report(fes, block='if', d_lo=0.01, d_hi=0.99)`** — Measured size of the cohesive (process) zone from the committed states: the interface points with damage in `(d_lo, d_hi)`.

</details>

<a id="mod-cohesive-3d-py"></a>

#### 📦 `cohesive_3d.py`

Delamination between bricks or tetrahedra. How to use it: [User Guide](USER_GUIDE.md#s-17j) and, with ply cracks, [here](USER_GUIDE.md#s-17l). All are also in `fea_engine`.

Import: `fea_engine.cohesive_3d`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class CohesiveLaw3D(K, t_n, t_s, G_Ic, G_IIc, eta=2.0, viscosity=0.0, residual=1e-12)`** ★ — `K`: stiffness before damage (stress per length).
  - `.virgin(n)` — State: largest separation, damage, damage in the stress, traction, separation, dissipated energy per area.
  - `.update(delta, state)` — `delta (n, 3)`: opening and two slidings.
- 🧱 **`class DelaminationFE3D(nodes, elements, minus, plus, law, E=None, nu=None, C=None, phase=None, cracked=None, direct_limit=60000, incompatible=True)`** ★ — Elastic solid with a cohesive interface.
  - 🏷️ `.damage` *(property)*
  - 🏷️ `.traction` *(property)*
  - 🏷️ `.separation` *(property)*
  - `.dissipated()` — Energy lost in the interface so far.
  - 🏷️ `.broken` *(property)* — Points of every face that carry no load any more `(F, corners)`.
  - `.cracked_area(limit=None)` — Area of the broken interface, or of all points with a damage of at least `limit`.
  - `.step(pdofs, pvals, tol=1e-06, max_iter=25, cutbacks=6, jumps=True)` — Move the unknowns `pdofs` to the total values `pvals`.
- 🧱 **`class CrackedLaminateFE3D(nodes, elements, minus, plus, law, E=None, nu=None, C=None, phase=None, Gc=None, ell=None, cracked=None, direct_limit=60000, **options)`** ★ (extends `DelaminationFE3D`) — Laminate whose plies can crack and whose interface can delaminate.
  - 🏷️ `.d` *(property)*
  - `.initialize_crack(nodes)` — Ply crack from the start, as in `PhaseFieldFE3D`.
  - `.energies()` — Dict: external `work` so far; `elastic` (with the interface), `cracks` (energy of the ply cracks, with those from the start), `delamination` (energy lost in the interface).
  - `.step(pdofs, pvals, tol=1e-06, tol_energy=1e-06, tol_d=0.0001, max_iter=1000, newton=25, jumps=True)` — Move the unknowns `pdofs` to the total values `pvals`.
- 🔧 **`split_interface(nodes, elements, above, region=None)`** ★ — Cut the mesh open between the elements marked in `above` (mask) and the others.

</details>

<a id="mod-phase-field-py"></a>

#### 📦 `phase_field.py`

Phase-field fracture finite element: Tri3/Quad4, AT1/AT2/PF-CZM, splits `none`/`amor`/`spectral`/`he`/`stress`, optional anisotropic stiffness and toughness, history field or bound irreversibility.

Import: `fea_engine.phase_field`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🧱 **`class PhaseFieldFE(nodes, elements, E, nu, Gc, ell, model='AT2', split='spectral', plane='strain', irreversibility='history', k=1e-08, thickness=1.0, ft=None, ...)`** ★ — Coupled displacement / damage finite-element model.
  - `.split_state(eps)` — eps (n,3) engineering strain -> (psi+, psi-, sig+, sig-, C+, C-).
  - `.driving_force(eps)` — Crack driving force per Gauss point.
  - `.psi_plus(U)`
  - `.use_assumed_shear()` — Replace gamma_xy in every element by its element average (Quad4).
  - `.set_contact(upper, lower, weights, kn, smooth=1e-06)` — Frictionless unilateral contact between horizontal crack faces.
  - `.assemble_u(U, d, want_K=True)`
  - `.elastic_energy(U, d)`
  - `.fracture_energy(d)`
  - `.crack_surface(d=None)` — Crack length (2-D) from the crack density function, `int (w(d)/ell + ell |grad d|^2) / c_w dA` (Kristensen et al. 2021, eq. 2.12).
  - `.initialize_crack(p0, p1, tol=1e-09)` — Phase-field pre-crack along the segment `p0 -> p1` (no geometric slit).
  - `.total_energy(U, d)`
  - `.damage_system(Hgp)`
  - `.solve_damage(Hgp, lb=None, fixed=None, fixed_vals=None, d0=None)` — Solve the (bound-constrained) damage equation for a given history field.
  - `.step(pdofs, pvals, solver='staggered', tol_energy=1e-06, tol_d=0.0001, tol_res=1e-08, max_iter=None, commit=True)` — Advance one load step with prescribed displacements `pvals` on `pdofs`.
  - `.rebuilt(nodes, elements)` — New model with the same material / regularisation parameters on another mesh.
  - `.commit_step(info)` — Commit a converged trial state returned by `step(..., commit=False)`.
- 🔧 **`solve_bounded_spd(A, b, lb, x0=None, fixed=None, fixed_vals=None, max_iter=60, solve=None)`** ★ — Minimise `0.5 x'Ax - b'x` subject to `x >= lb` (A sparse SPD).
- 🔧 **`run_displacement_control(model, fixed_dofs, load_dofs, load_pattern, amplitudes, solver='staggered', fixed_vals=None, callback=None, max_cutbacks=6, adaptive=False, jump=0.5, ...)`** ★ — Drive `model` through prescribed amplitudes of a displacement pattern.
- 🔧 **`analytic_homogeneous_response(eps, Ep, Gc, ell, model='AT2')`** ★ — Closed-form 1-D homogeneous response (stress, damage) for a bar with unsplit energy and effective modulus `Ep` (monotonic loading).

</details>

<a id="mod-phase-field-tabulated-py"></a>

#### 📦 `phase_field_tabulated.py`

Phase-field fracture on a Quad4 mesh when the material is given as a stiffness `D(d)` rather than as `E` and `nu`. Use it with a homogenized cell whose stiffness depends on one damage value, for example `rom_engine.DegradedStiffnessTable`. `TabulatedPhaseFieldFE` is also importable from `fea_engine`.

Import: `fea_engine.phase_field_tabulated`.

The energy is the AT2 form with no tension-compression split: `0.5 eps . D(d) . eps` plus the usual fracture term in `Gc` and `ell`. `table(d, derivative)` must return an array of shape `d.shape + (3, 3)` for `(xx, yy, xy)` with engineering shear. `derivative` is 0, 1 or 2.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class TabulatedPhaseFieldFE(nodes, elements, table, Gc, ell, thickness=1.0)`** ★ — `nodes` (N, 2), `elements` (E, 4) counter-clockwise, `table(d, derivative)`, `Gc`, `ell`.
  - `.stiffness(d=None)` — Sparse displacement stiffness at the nodal damage `d`.
  - `.step(dofs, values, tol=0.002, max_iter=300)` — Advance to the prescribed displacements `U[dofs] = values`.

</details>

<a id="mod-phase-field-anisotropic-py"></a>

#### 📦 `phase_field_anisotropic.py`

Material input for cracks inside a ply. How to use it: [User Guide](USER_GUIDE.md#s-17d).

Import: `fea_engine.phase_field_anisotropic`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`orthotropic_stiffness(E1, E2, E3, G12, nu12, nu13, nu23, angle=0.0)`** ★ — 4x4 stiffness for `(eps_xx, eps_yy, eps_zz, gamma_xy)` of a ply with fibres at `angle` degrees in the plane.
- 🔧 **`fibre_tensor(angle, ratio)`** ★ — Tensor `A` for which a crack along the fibres costs `Gc` and one across the fibres `ratio * Gc`.
- 🔧 **`surface_energy(direction, A, Gc=1.0)`** ★ — Energy per area of a straight crack running at `direction` degrees: `Gc sqrt(n.A.n)`.
- 🔧 **`kink_angle(K_II_over_K_I, A, crack_angle=0.0)`** ★ — `(direction, load factor)` of a small kink, both from Griffith's criterion with direction-dependent toughness.

</details>

<a id="mod-phase-field-benchmarks-py"></a>

#### 📦 `phase_field_benchmarks.py`

SENT tension/shear benchmark set with a Griffith reference and a reproducibility record.

Import: `fea_engine.phase_field_benchmarks`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🧱 **`class BenchmarkRecord()`** ★
  - `.to_json()`
- 🔧 **`build_sent(n=30, loading='tension', ell=None, model='AT2', split='spectral', irreversibility='history', E=210.0, nu=0.3, Gc=0.0027, k=1e-08, ell_over_h=2.0, ft=None)`** ★ — Unit square, horizontal notch from the left edge to the plate centre, modelled as a slit (nodes duplicated; the notch faces are traction-free and the damage field is free there).
- 🔧 **`default_schedule(loading='tension', ell_over_h=2.0, n=30)`** — Coarse increments to 4e-3 mm (tension) then fine ones through failure.
- 🔧 **`crack_path(m, threshold=0.9)`** — Nodes with d > threshold ordered by x, and the angle (deg, measured from +x) of the line from the notch tip (0.5, 0.5) to the damaged node farthest from the tip.
- 🔧 **`griffith_reference(n=30, E=210.0, nu=0.3, Gc=0.0027, loading='tension')`** ★ — Sharp-crack LEFM onset for the SENT geometry: elastic solve (d = 0) with unit top displacement, K_I/K_II/J by the interaction integral, and the Griffith displacement `amp_c = sqrt(Gc / J1)` (`J ~ amp^2`) with the corresponding force.
- 🔧 **`run_sent(n=30, loading='tension', solver='staggered', schedule=None, tol_energy=1e-06, tol_d=0.0001, tol_res=1e-08, with_reference=True, run_kw=None, **build_kw)`** ★ — Run one SENT case end to end and return `(record, curves)`.
- 🔧 **`convergence_study(ns=(20, 30, 40), loading='tension', solver='staggered', ell=None, **kw)`** ★ — Peak force/displacement versus mesh size at FIXED `ell` (`ell` defaults to the value used by the finest mesh with `ell/h = 2`) so that the h-dependence is isolated from the ell-dependence.

</details>

<a id="mod-phase-field-dynamic-py"></a>

#### 📦 `phase_field_dynamic.py`

Explicit dynamic phase-field fracture with energy ledger.

Import: `fea_engine.phase_field_dynamic`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`lumped_mass(model, rho)`** ★ — Row-sum lumped mass per dof (length `2 nn`).
- 🔧 **`stable_dt(model, rho, safety=0.9)`** ★ — CFL step `safety * 2 / omega_max` with `omega_max^2` the largest eigenvalue of `M^-1/2 K M^-1/2` (lumped mass, undamaged stiffness, which bounds the damaged one), from a Lanczos solve.
- 🔧 **`solve_dynamic_explicit(model, rho, dt, n_steps, bc_dofs, bc_velocity, damage_every=1, record_every=1, callback=None)`** ★ — Explicit dynamic phase-field run from rest. `bc_dofs`: prescribed-velocity dofs; `bc_velocity(t)` returns their velocities (array or scalar) at time `t`.
- 🔧 **`kalthoff_winkler(h=1.0, ell=None, E=190000.0, nu=0.3, rho=8e-09, Gc=22.2, v0=16500.0, t_ramp=1e-06, model='AT2', split='spectral', separation=9.0, width=100.0, ...)`** ★ — Kalthoff-Winkler plate (100 x 100 mm, two 50 mm notches `separation` apart, projectile velocity `v0` on the edge between the notches), in mm, N, tonne, s.
- 🔧 **`kw_crack_angles(model, info, threshold=0.5)`** ★ — Crack angles (deg from +x) of the upper and lower branches measured from the notch tips to the farthest damaged node (d > threshold) that lies on the far side of the respective notch line and ahead of the tip.

</details>

<a id="mod-phase-field-adaptive-py"></a>

#### 📦 `phase_field_adaptive.py`

Damage-driven crack-path refinement of Tri3 phase-field meshes.

Import: `fea_engine.phase_field_adaptive`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`quads_to_tris(nodes, elements)`** ★ — Split Quad4 cells into two Tri3 each (alternating diagonal).
- 🔧 **`element_size(model)`** — Longest edge of every element.
- 🔧 **`mark_for_damage(model, h_target, d_threshold=0.05, d_front=0.5, radius=None, seeds=())`** ★ — Boolean mask of elements to refine (see module docstring).
- 🔧 **`refine_model(model, marked)`** ★ — Refine `model` where `marked` and transfer the committed state.
- 🔧 **`run_adaptive(model, bc_fn, amplitudes, h_target, solver='staggered', seeds=(), d_threshold=0.05, d_front=0.5, radius=None, max_passes=8, initial_passes=6, **step_kw)`** ★ — Displacement-controlled run with solution-driven refinement.

</details>

<a id="mod-phase-field-delamination-py"></a>

#### 📦 `phase_field_delamination.py`

Phase-field DCB / ENF / displacement-ratio MMB with a weak interface band and an LEFM compliance-method reference. How to choose the settings: [User Guide](USER_GUIDE.md#s-17c).

Import: `fea_engine.phase_field_delamination`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🔧 **`build_delamination(kind='dcb', L=50.0, h=1.5, a0=None, dy_div=8, aspect=1.1, ell_over_dy=2.0, E=135.0, nu=0.0, G_Ic=0.00028, bulk_factor=10.0, band=1.0, model='AT2', ...)`** ★ — Build a phase-field delamination model.
- 🔧 **`lefm_reference(kind='dcb', da_cells=2, **kw)`** ★ — LEFM onset from the elastic compliance method on the same mesh family.
- 🔧 **`crack_extension(m)`** — Crack extension from the crack-density integral, `Gamma - Gamma_0` (Kristensen et al. 2021, eq. 2.12); includes diffuse growth, not only d > 0.9.
- 🔧 **`crack_length(m, info, threshold=0.9)`** — Largest x of nodes with d > threshold inside the weak band (|y| <= 1.5 ell).
- 🔧 **`run_delamination(kind='dcb', schedule=None, n_steps=40, amp_max_over_c=1.5, refine_near=(0.85, 1.25), n_fine=40, solver='staggered', tol_energy=1e-06, tol_d=0.0001, ...)`** ★ — Run one case; returns `(record, curves, model)`.
- 🔧 **`apparent_toughness(curves, kind='dcb', a_span=10.0, a_step=0.25, **build_kw)`** — Apparent toughness along a phase-field load curve, `G_app / G_Ic`.

</details>

<a id="mod-phase-field-effective-toughness-py"></a>

#### 📦 `phase_field_effective_toughness.py`

Band toughness that makes a diffuse crack on a weak interface dissipate the intended energy (Fear, Wang & Harvey 2025; Fear & Harvey 2026).

Import: `fea_engine.phase_field_effective_toughness`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`effective_toughness_closed_form(G_int, G_bulk, ell, b)`** — Hansen-Doerr form (no strain-energy history, uniform profile): eq. (42).
- 🔧 **`mode2_history_coefficients(nu=0.0, plane='strain')`** — `(A_tension, A_compression)` with `H(x) = G_int A / (x s(x))` for a mode-II crack.
- 🔧 **`mixed_mode_history_coefficients(mode_mix, nu=0.0)`** — `(A_strong, A_weak)` of `H = G_int A / (x s)` on the two sides of a mixed-mode crack.
- 🔧 **`effective_toughness(G_int, G_bulk, ell, b, nu=0.0, method='williams', x_cut=None, X=None, plane='strain', strip=0.0, model='AT2', offset=0.0, mode_mix=None)`** — Effective band toughness `Gc_eff` (same units as `G_int`).

</details>

<a id="mod-phase-field-sharp-interface-py"></a>

#### 📦 `phase_field_sharp_interface.py`

Sharp-diffusive phase-field model of a weak interface (Omega^2 / p-model after Qin & Feng 2026): stiffness loss in one element layer, fracture energy in a phase field that does not soften the arms. How to use it: [User Guide](USER_GUIDE.md#s-17c).

Import: `fea_engine.phase_field_sharp_interface`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🧱 **`class SharpInterfaceFE(nodes, elements, interface, E, nu, G_int, sigma_c, tau_c, ell, G_arm=None, p=1.5, assumed_shear=True, G_IIc=None, eta=None, C=None)`** — Elastic arms joined by a one-element interface layer (plane strain, Quad4).
  - `.set_toughness(G_Ic, G_IIc=None)` — Toughness as a function of position: arrays (one value per interface Gauss point, at `x = N @ nodes[:, 0]`) or scalars.
  - `.constrain(dofs, coef, stiffness)` — Load through `coef . U[dofs] = delta` (set `self.delta`), for example a lever.
  - `.set_dead_load(dofs, forces)` — Constant nodal forces (for example a weight) that act in every step, in addition to the test load.
  - `.load_value(U=None)`
  - `.set_crack(nodes)` — Fix `phi = 1` on the faces of an existing crack and relax the phase field around it.
  - `.step(pdofs, pvals, tol=1e-07, max_iter=40, max_damped=200, commit=True, mix_tol=0.002, max_mix=12)` — One load step, see :meth:`_step`.
  - `.jump(height)` — Crack part of the opening and sliding `(x, dn, dt)` of the layer (thickness `height`), at Gauss points.
- 🔧 **`cohesive_law(phi, sigma_c, G, p=1.5)`** — `(jump, traction)` of the p-model for phase-field values `phi`.
- 🔧 **`bk_toughness(mix, G_Ic, G_IIc, eta=2.0)`** — Benzeggagh-Kenane toughness `G_Ic + (G_IIc - G_Ic) mix^eta` for `mix = G_II / G`.
- 🔧 **`mixed_toughness(mix, G_Ic, G_IIc=None, eta=None)`** — Toughness at `mix = G_II / G`: linear law `G_I/G_Ic + G_II/G_IIc = 1` or, with `eta`, B-K.
- 🔧 **`build_sharp_delamination(kind='dcb', L=30.0, h=1.5, a0=15.0, ell=0.33, ell_over_h=12, window=(1.5, 6.0), E=135.0, nu=0.0, G_int=0.00028, sigma_c=0.1, tau_c=None, G_arm=None, ...)`** — `(model, fixed, load, pattern, info)` for a DCB, ENF or displacement-ratio MMB specimen.
- 🔧 **`sharp_lefm_table(kind='dcb', L=30.0, h=1.5, a0=15.0, ell=0.33, ell_over_h=12, window=(1.5, 6.0), E=135.0, nu=0.0, G_int=0.00028, ratio=1.0, spacing=0.4, G_IIc=None, ...)`** — Elastic stiffness against crack length on the same mesh: `a, K, dK` plus `amp_c, force_c` at `a0`.
- 🔧 **`run_sharp_delamination(kind='dcb', amps=None, front=0.9, tol=1e-07, max_cutbacks=3, callback=None, solver='condensed', **kw)`** ★ — Run one specimen through `amps` (multiples of the LEFM critical amplitude).

</details>

<a id="mod-phase-field-condensed-py"></a>

#### 📦 `phase_field_condensed.py`

Fast solver for the sharp-interface model: the elastic arms are eliminated once and only interface unknowns are iterated. Same equations and results as `SharpInterfaceFE.step`, and more robust when the crack jumps.

Import: `fea_engine.phase_field_condensed`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class CondensedSolver(m, fixed, load=None, pattern=None)`** — `step(amp)` for a `SharpInterfaceFE` model `m`.
  - `.step(amp, tol=1e-07, max_iter=60, mix_tol=0.002, max_mix=12, max_damped=150)` — Advance to `amp`. Returns `converged, iterations, damped, load, elastic` (`load` is work-conjugate to `amp`).
- 🔧 **`solve_elastic_contact(fe, dofs, values, tol=1e-10, max_iter=200)`** — `(U, f)` of an undamaged linear elastic `PhaseFieldFE` with frictionless contact and `U[dofs] = values`; `f` = internal force.

</details>

<a id="mod-phase-field-specimens-py"></a>

#### 📦 `phase_field_specimens.py`

DCB, ENF and lever-loaded MMB specimens with orthotropic arms, for comparison with experiments. Worked example: `fea_engine/examples/delamination_validation/`.

Import: `fea_engine.phase_field_specimens`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🧱 **`class RCurve(G0, G1, length)`** ★ — Toughness rising from `G0` to `G1` over a growth of a few `length`; call it with the growth.
  - `.__call__(da)`
  - `.scaled(factor)`
  - `RCurve.fit(da, G)` *(classmethod)* — Least-squares fit to measured growth and toughness.
- 🧱 **`class DelaminationSpecimen(kind, mat, a0, c=None, ell=0.33, ell_over_h=12, window=(1.5, 10.0), eta=None, crack=None, lever_weight=None, p=1.5)`** ★ — One DCB, ENF or MMB specimen (loads are returned for the full width).
  - `.elastic_stiffness(delta=0.01)` — Load per load-point displacement of the undamaged specimen (full width).
  - `.front(level=0.9)` — Last position with `phi > level`.
  - `.run(deltas, stop_drop=0.7, max_growth=None, cutbacks=4, callback=None)` — Follow `deltas`; returns arrays `delta, P, front`.
  - `.result()`
  - `.work_mix()` — Mean share of shear work on the newly broken interface (local `G_II/G`).
- 🔧 **`orthotropic_plane_strain(E11, E33, G13, nu12, nu13, nu23)`** — 3x3 stiffness for `(eps_xx, eps_yy, gamma_xy)` of a unidirectional ply (`E22 = E33`).
- 🔧 **`dcb_toughness(P, delta, a, width)`** — `(G, shift)` from DCB data by modified beam theory (ASTM D5528): `G = 3 P delta / (2 b (a + shift))`.
- 🔧 **`crack_length_correction(E11, E33, G13)`** — `chi` of ASTM D6671: the crack acts longer by `chi h` (mode I) and `0.42 chi h` (mode II).
- 🔧 **`beam_onset(kind, mat, a, c=None, eta=None, Gc=None, lever_weight=None)`** — `(P, G_II/G)` at crack onset from corrected beam theory, independent of the finite-element model.

</details>

<a id="mod-phase-field-3d-py"></a>

#### 📦 `phase_field_3d.py`

Phase-field fracture in 3-D. How to use it: [User Guide](USER_GUIDE.md#s-17k). Also in `fea_engine`.

Import: `fea_engine.phase_field_3d`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class PhaseFieldFE3D(nodes, elements, E=None, nu=None, C=None, k=1e-06, phase=None, Gc=None, ell=None, model='AT2', irreversibility='history', split='none', A=None)`** ★ — `nodes (N, 3)`, `elements (E, 8 | 4)`; `E, nu` or `C` (6x6 stiffness, any elastic symmetry); `k`: share of the stiffness that is never lost. Plies of different direction: `C (m, 6, 6)` and `phase (E,)`, the number of the stiffness of each element.
  - `.strain(U)` — Strain at all Gauss points `(E, q, 6)`.
  - `.assemble_u(U, d=None, want_K=True)` — Internal forces and, unless `want_K=False`, the stiffness (sparse, 3 x 3 blocks) at `U` and damage `d`.
  - `.elastic_energy(U, d=None)`
  - `.solve_u(pdofs, pvals, force=None, d=None, tol=1e-08, maxiter=None, commit=True)` — Displacements for the prescribed values `pvals` of the unknowns `pdofs`, nodal `force` and damage `d`.
  - `.psi_plus(U)` — Energy density that drives the damage, at the Gauss points `(E, q)`.
  - `.crack_surface(d=None)` — Crack area from the damage field; with `A` each part counts `sqrt(n .
  - `.fracture_energy(d=None)`
  - `.total_energy(U, d)`
  - `.damage_system(H)` — Matrix and right side of the damage equation for the driving energy `H (E, q)`.
  - `.solve_damage(H, lb=None, d0=None, fixed=None, fixed_vals=None, tol=1e-10)` — Damage for the driving energy `H`, not below `lb`.
  - `.initialize_crack(nodes)` — Crack from the start: damage 1 at the given nodes (numbers or mask) with its natural profile around.
  - `.step(pdofs, pvals, solver='staggered', tol_energy=1e-06, tol_d=0.0001, tol_res=1e-06, max_iter=None, commit=True)` — One load step with the values `pvals` for the unknowns `pdofs`, alternating between displacements and damage until the energy changes by less than `tol_energy` (relative) and the damage by less than `tol_d`.
  - `.commit_step(info)` — Accept a state returned by `step(..., commit=False)`.
- 🔧 **`shifted_nodes(nodes, elements, share=0.3, keep=None, seed=0)`** ★ — Copy of `nodes` with the inner ones moved at random, by up to `share` of their shortest edge in every direction.

</details>

<a id="grp-fea-constitutive"></a>

### Constitutive models and unit cells

<a id="mod-homogenization-py"></a>

#### 📦 `homogenization.py`

Effective linear elastic stiffness of unit cells. How to use it: [User Guide](USER_GUIDE.md#s-17e). All names are also in `fea_engine`.

Import: `fea_engine.homogenization`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🧱 **`class UnitCell(mesh, phases, phase=None, kind='full', quad_order=None)`** ★ — Rectangular (2-D) or box-shaped (3-D) unit cell.
  - 🏷️ `.fractions` *(property)* — Volume fraction of each phase in the box; the rest is holes.
  - `.solve(bc='periodic')` — Effective stiffness (6x6, or 3x3 in plane stress).
  - `.fields(strain=None, stress=None)` — Local fields for a macroscopic `strain` or `stress` after :meth:`solve`.
- 🔧 **`orthotropic_solid(E1, E2, E3, G12, G13, G23, nu12, nu13, nu23, axis='z')`** ★ — 6x6 stiffness of an orthotropic material whose direction 1 (fibre) is along `axis`.
- 🔧 **`engineering_constants(C, axis='z')`** ★ — `E1 ... nu23` of a 6x6 stiffness with direction 1 along `axis` (inverse of :func:`orthotropic_solid`).
- 🔧 **`voigt_reuss(fractions, phases)`** ★ — `(C_voigt, C_reuss)`: uniform-strain and uniform-stress averages, bounds for any arrangement.
- 🔧 **`hashin_shtrikman(f2, mat1, mat2)`** ★ — `((K_low, K_high), (G_low, G_high))` of an isotropic mixture of two isotropic materials (3-D); `f2` = fraction of 2.
- 🔧 **`laminate_stiffness(fractions, phases, normal='x')`** ★ — Exact 6x6 stiffness of a stack of flat layers (stress on the layer plane and strain in it are uniform).
- 🔧 **`fibre_cell_mesh(fraction, packing='square', h=None, radius=1.0, hole=False, quadratic=True, n_fibres=12, seed=0, min_gap=None)`** ★ — Cross-section of a unidirectional composite: `(mesh, phase)` with phase 0 = matrix, 1 = fibre (along z).

</details>

<a id="mod-viscoelasticity-py"></a>

#### 📦 `viscoelasticity.py`

Linear viscoelasticity (generalised Maxwell). How to use it: [User Guide](USER_GUIDE.md#s-17f). All names are also in `fea_engine`.

Import: `fea_engine.viscoelasticity`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class MaxwellMaterial(C_inf, branches=())`** ★ — `C(t) = C_inf + sum_i C_i exp(-t / tau_i)`; every `C_i` symmetric and not negative (6x6).
  - `MaxwellMaterial.isotropic(E, nu, prony)` *(classmethod)* — `E, nu`: response to a sudden load.
  - 🏷️ `.C0` *(property)* — Stiffness for a sudden load.
  - `.relaxation(t)` — `C(t)`; an array of times gives an array of matrices.
  - `.carson(s)` — `s` times the Laplace transform of `C(t)`: the stiffness that enters the correspondence principle.
  - `.shifted(a_T)` — The same material at another temperature: all times multiplied by the shift factor `a_T` (below 1 when hotter).
- 🧱 **`class ViscoelasticStructure(mesh, materials, fixed, phase=None, kind='plane strain', thickness=1.0)`** ★ (extends `_Stepper`) — Quasi-static structure of one or more viscoelastic or elastic materials.
  - `.step(dt, force=None, displacement=None)` — Advance by `dt` (0 for a sudden change) to the given total nodal `force` (all degrees of freedom) and `displacement` of the `fixed` ones (array in the order of `self.fixed`, or one number for all).
  - `.run(times, force=None, displacement=None)` — Step through `times` (the first may equal the current time: sudden load).
  - `.element_stress()` — Average stress (6 components) of each element.
- 🧱 **`class ViscoelasticCell(mesh, phases, phase=None, cases=1)`** ★ (extends `_Stepper`) — Periodic unit cell with viscoelastic and elastic phases (`mesh`, `phase` as in `UnitCell`, kind `"full"`).
  - `.reset(cases=1)` — Virgin material, time 0, `cases` load histories in parallel.
  - `.step(dt, strain=None, stress=None)` — Advance by `dt` (0 for a sudden change).
  - `.relaxation(times)` — Effective stiffness `C(t)` at `times`: stress after a sudden, constant unit strain.
  - `.creep(times)` — Effective compliance `S(t)` at `times`: strain after a sudden, constant unit stress.
  - `.carson(s)` — Effective stiffness in the transformed domain (correspondence principle): an elastic solve with `material.carson(s)`.
  - `.element_stress(case=0)` — Average stress of each element for one load case.
- 🔧 **`fit_prony(t, modulus, taus=None)`** ★ — Fit relaxation data: `(M0, [(fraction, tau), ...])` with `M(t) = M0 (1 - sum f + sum f exp(-t / tau))`.

</details>

<a id="mod-viscoplasticity-py"></a>

#### 📦 `viscoplasticity.py`

Rate-dependent plasticity (Lemaitre-Chaboche), Norton creep and rate-independent plasticity. How to use it: [User Guide](USER_GUIDE.md#s-17g). All names are also in `fea_engine`.

Import: `fea_engine.viscoplasticity`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class ViscoplasticMaterial()`** ★ — `E, nu`: elastic. `sigma_y, H, Q, b`: yield stress and isotropic hardening `H p + Q (1 - exp(-b p))`.
  - 🏷️ `.G` *(property)*
  - 🏷️ `.C` *(property)*
  - `.yield_stress(p)`
  - `ViscoplasticMaterial.norton(E, nu, A, n)` *(classmethod)* — Elastic material with creep rate `A sigma^n` in uniaxial tension.
  - `.update(eps, state, dt)` — Implicit step at many points: `eps (N, 6)` total strain, `state = (eps_p, p, X)` with shapes `(N, 6), (N,), (N, m, 6)`.
  - `.virgin(N)`
- 🧱 **`class ViscoplasticStructure(mesh, materials, fixed, phase=None, kind='plane strain', thickness=1.0, quad_order=None)`** ★ (extends `_Model`) — Quasi-static structure. `mesh, phase, kind, thickness, fixed` as in `ViscoelasticStructure`; `materials`: list of `ViscoplasticMaterial`, `GlassyPolymerMaterial`, `Material` or 6x6 stiffness.
  - `.step(dt, force=None, displacement=None, tol=1e-09, max_iter=25, cutbacks=8)` — Advance by `dt` to the given total `force` and `displacement` of the `fixed` degrees of freedom.
  - `.run(times, force=None, displacement=None, **options)` — Step through `times` (a first entry equal to the current time is a sudden load); constants or functions of time.
- 🧱 **`class ViscoplasticCell(mesh, phases, phase=None, quad_order=None)`** ★ (extends `_Model`) — Periodic unit cell (`mesh, phase` as in `UnitCell`, kind `"full"`) with viscoplastic and elastic phases.
  - `.step(dt, strain=None, stress=None, thermal=None, tol=1e-09, max_iter=25, cutbacks=8)` — Advance by `dt`. Per component give the macroscopic `strain` or, where `strain` is `nan`, the `stress` (0 by default).
  - `.run(times, strain=None, stress=None, **options)` — Step through `times`; `strain` and `stress` as in :meth:`step`, constants or functions of time.

</details>

<a id="mod-glassy-polymer-py"></a>

#### 📦 `glassy_polymer.py`

Epoxy and other glassy polymers: stress-activated, pressure-dependent relaxation. How to use it: [User Guide](USER_GUIDE.md#s-17h). Also in `fea_engine`.

Import: `fea_engine.glassy_polymer`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class GlassyPolymerMaterial(E, nu, prony, sigma_0, alpha=0.0, a_T=1.0)`** ★ — `E, nu`: response to a sudden small load.
  - `GlassyPolymerMaterial.from_decades(E, nu, slope, g_inf, sigma_0, alpha=0.13, decades=range(-3, 17), a_T=1.0)` *(classmethod)* — One time constant per decade (`10d` for `d` in `decades`) with fractions proportional to `exp(slope * i)` that add up to `1 - g_inf`.
  - 🏷️ `.C` *(property)*
  - `.linear()` — The linear viscoelastic material it becomes at low stress (needs `g_inf > 0`).
  - `.virgin(N)` — State: total strain, `-ln a`, stress-like strain of every branch.
  - `.driving_stress(sig)`
  - `.update(eps, state, dt)` — Implicit step: `(sigma, tangent, new_state)` for total strains `eps (N, 6)`.

</details>

<a id="mod-bonded-cell-py"></a>

#### 📦 `bonded_cell.py`

Unit cell with a cohesive, frictional bond between fibres and matrix. How to use it: [User Guide](USER_GUIDE.md#s-17i). `Bond` and `BondedCell` are also in `fea_engine`.

Import: `fea_engine.bonded_cell`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class Bond()`** ★ — `N, S`: strength in opening and sliding.
  - 🏷️ `.lam_f` *(property)*
  - `.update(jump, state, dt)` — `jump (M, 3)`: opening, in-plane and axial sliding.
- 🧱 **`class BondedCell(mesh, phases, phase, bond, quad_order=None)`** ★ (extends `ViscoplasticCell`) — Periodic cell as `ViscoplasticCell` with a :class:`Bond` between phase 0 (matrix) and phase 1 (fibres).
  - 🏷️ `.damage` *(property)*
- 🔧 **`split_phases(mesh, phase)`** — Give phase 1 its own nodes along the boundary with phase 0.

</details>

<a id="mod-polymer-laws-torch-py"></a>

#### 📦 `polymer_laws_torch.py`

Epoxy laws with automatic gradients (optional PyTorch). How to use it: [User Guide](USER_GUIDE.md#s-17h).

Import: `fea_engine.polymer_laws_torch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`point_test(params, times, strain=None, stress=None, component=0, decades=range(-3, 17), a_T=1.0, size=None, device='cpu')`** — Stress over time for a prescribed `strain` in `component` (0 = xx, 3 = xy), or strain for a prescribed `stress`. Returns a float64 torch tensor.
- 🔧 **`fit(tests, start, bounds=None, fixed=None, decades=range(-3, 17), gradients='difference', **options)`** — Least-squares fit. `start`: dict of the parameters to find; `fixed`: dict of the others; `bounds`: `{name: (low, high)}`.

</details>

<a id="grp-fea-performance"></a>

### Performance and differentiation

<a id="mod-vectorized-assembly-py"></a>

#### 📦 `vectorized_assembly.py`

Tensorised global stiffness assembly with no Python loop over elements. Use it for speed on large meshes. (Some functions use PyTorch, optional.)

Import: `fea_engine.vectorized_assembly`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`build_B_batched(shape_grad, dofs_per_node)`** — Batched strain-displacement operator B for EVERY element and Gauss point in one array call: the same row-construction convention every existing dofs_per_node=2 (Quad4PlaneStress, Quad8PlaneStress) or dofs_per_node=3 (Hex8Solid3D, Hex20Solid3D) element's own B_matrix() already uses, vectorized over (n_elements, n_gauss) instead of computed once per Gauss point inside a per-element Python loop.
- 🔧 **`tensorized_element_stiffness(mesh_transform, D, thickness=1.0)`** — All `n_elements` local stiffness matrices in one pass (no Python loop over elements) via a single einsum contraction over precomputed B/JxW tensors.
- 🔧 **`scatter_global_stiffness(ke, connectivity, dofs_per_node, n_dof, sparse=False)`** — Vectorized (no Python loop over elements) scatter-add of a stacked local-stiffness array into a global matrix -- the second half of "no per-element loop anywhere in this path".
- 🔧 **`assemble_stiffness_vectorized(fesystem, D, gauss_order=None, thickness=1.0, chunk_size=None, backend='numpy', device='cpu')`** — Additive, opt-in alternative to `FESystem.assemble_stiffness()`'s per-element Python loop: computes and scatters the stiffness contribution of every block in `fesystem._blocks` via the tensorized path, ADDING into `fesystem.K` exactly like the existing per-element loop does (never resetting it: calling this more than once, or mixing it with ordinary `assemble_stiffness()` calls, accumulates the same way the existing per-element path always has).

</details>

<a id="mod-batched-kernels-py"></a>

#### 📦 `batched_kernels.py`

Infrastructure for opt-in batched nonlinear element kernels: the batch-method protocol, memory-bounded chunking, vectorised DOF map and scatter, and the per-block reference-geometry cache used by `FESystem(..., vectorized=True)` assembly.

Import: `fea_engine.batched_kernels`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 4 classes &nbsp;·&nbsp; 🔧 13 functions</summary>

- 🔧 **`supports_batch(formulation)`** — True if the formulation sets `supports_batch` and defines `internal_force_batch` and `tangent_stiffness_batch`.
- 🔧 **`batch_unavailable_reason(formulation)`** — None if the formulation can be batched, else a short reason string.
- 🔧 **`n_strain_components(dim)`** — Independent symmetric strain components: 1, 3, 6 for dim 1, 2, 3.
- 🔧 **`default_bytes_per_element(n_gauss, ndof, dim, kind='tangent')`** — Generic working-memory estimate in bytes per element (float64), for `kind` "force" or "tangent".
- 🔧 **`bytes_per_element(formulation, kind='tangent', n_gauss=None)`** — Working bytes per element: the element's own `batch_bytes_per_element(kind)` if it has one, else the generic estimate.
- 🔧 **`chunk_size_for(bytes_per_elem, budget_bytes=268435456)`** — Largest number of elements whose estimated working memory fits the budget (at least 1).
- 🔧 **`chunk_slices(n_elements, chunk_size=None, bytes_per_elem=None, budget_bytes=268435456)`** — Split `range(n_elements)` into consecutive slices by an explicit size or a memory budget.
- 🔧 **`map_chunks(fn, n_elements, chunk_size=None, bytes_per_elem=None, budget_bytes=268435456)`** — Call `fn(slice)` for every chunk and concatenate the per-chunk arrays along the element axis.
- 🔧 **`element_dof_map(connectivity, dofs_per_node)`** — (E, n_nodes\*dofs_per_node) global DOF numbers in the order `FESystem` uses.
- 🔧 **`scatter_add_vector(n_dof, dofs, fe)`** — Sum element vectors into a global vector (bincount; repeated indices are summed).
- 🔧 **`scatter_add_matrix(K, dofs, Ke)`** — Sum element matrices into a dense global matrix in place (bincount or `np.add.at`, chosen by size).
- 🔧 **`build_sparse_pattern(dofs, n_dof)`** — CSR pattern and entry-to-data position map for element matrices scattered through `dofs` (E, ndof).
- 🔧 **`scatter_add_csr_data(data, pattern, sl, Ke)`** — Add element matrices of the elements in slice `sl` into a CSR data array in place (bincount over the cached positions).
- 🧱 **`class SparsePattern(indices, indptr, pos, dofs, n_dof)`** — CSR sparsity pattern of one block's tangent plus the position map.
  - `.nnz` *(property)* — Number of stored entries.
  - `.nbytes` *(property)* — Memory in bytes.
- 🧱 **`class SparsePatternCache()`** — Per-block `SparsePattern` store; rebuilt when the element-to-DOF map changes.
  - `.clear()` — Empty the cache.
  - `.nbytes` *(property)* — Memory in bytes.
- 🧱 **`class BlockGeometry(shape_grad, JxW, dofs, connectivity, gauss_order, nodes_copy)`** — Reference-configuration data of one block (dN/dX, det(J0)\*w, DOF map) plus the inputs it was built from.
  - `.nbytes` *(property)* — Memory in bytes.
  - `.is_current(nodes, connectivity, gauss_order)` — True if built from exactly these nodes, connectivity and Gauss order.
- 🧱 **`class BlockGeometryCache()`** — Per-block `BlockGeometry` store with exact invalidation (rebuilt when nodes, connectivity or Gauss order change).
  - `.clear(key='__all__')` — Empty the cache.
  - `.nbytes` *(property)* — Memory in bytes.

</details>

<a id="mod-batched-kernels-torch-py"></a>
#### 📦 `batched_kernels_torch.py`

Optional PyTorch backend for the batched total-Lagrangian kernels (Quad4PlaneStressTL, Hex8SolidTL, Hex20SolidTL, Tet10SolidTL). The kernels are written once for an array namespace (numpy or torch); tested against the NumPy kernels (29 tests pass, including autograd and a CUDA check). Structural blocks only; no timing yet.

Import: `fea_engine.batched_kernels_torch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`tl_internal_force(xp, dN, JxW, u, D, eye)`**, **`tl_tangent(xp, dN, JxW, u, D, eye)`** — The kernels for `xp` = numpy or torch (differentiable with torch).
- 🔧 **`internal_force_batch_torch(element, coords, u, mat, thickness=1.0, geometry=None, device='cpu', dtype=None)`**, **`tangent_stiffness_batch_torch(...)`** — Element-level, numpy in / numpy out.
- 🔧 **`assemble_internal_force_torch(fes, u_global, mat, device='cpu', chunk_size=None, dtype=None, **kwargs)`**, **`assemble_tangent_stiffness_torch(fes, u_global, mat, device='cpu', sparse=False, chunk_size=None, dtype=None, **kwargs)`** — Whole-system assembly (dense, or CSR with `sparse=True`); contact, springs, constraints and element state are refused.
- 🔧 **`supports_torch_kernel(formulation)`** — True for the four supported element classes.

</details>

<a id="mod-beam2d-reissner-vectorized-py"></a>

#### 📦 `beam2d_reissner_vectorized.py`

Vectorised (no Python element loop) internal force and tangent for the geometrically exact 2-D Reissner beam. Use it for large beam models in nonlinear solves.

Import: `fea_engine.beam2d_reissner_vectorized`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`internal_force_batched(elem_coords_all, u_elem_all, mat)`** — Batched Beam2DReissner.internal_force(): elem_coords_all (n,2,2), u_elem_all (n,6), mat=(E,G,A,I,kappa_s) CONSTANT across all n elements (homogeneous material per block, same scope restriction vectorized_assembly.py's own tensorized_element_stiffness() already imposes) -> f_global (n,6).
- 🔧 **`tangent_stiffness_batched(elem_coords_all, u_elem_all, mat)`** — Batched Beam2DReissner.tangent_stiffness() -> K_global (n,6,6).
- 🔧 **`scatter_global_force(fe, connectivity, dofs_per_node, n_dof)`** — Vectorized (no Python loop over elements) scatter-add of a stacked local-force array (n_elements, n_edof) into a global force vector -- the force-vector counterpart of vectorized_assembly.
- 🔧 **`assemble_internal_force_vectorized(fesystem, u_global, mat, block_name=None)`** — Additive, opt-in alternative to FESystem.assemble_internal_force() for a Beam2DReissner block -- returns a fresh global force vector (does not mutate fesystem, matching assemble_internal_force()'s own return-only convention).
- 🔧 **`assemble_tangent_stiffness_vectorized(fesystem, u_global, mat, block_name=None, sparse=False)`** — Additive, opt-in alternative to FESystem.assemble_tangent_ stiffness() for a Beam2DReissner block -- same scope/return/u_global convention as assemble_internal_force_vectorized() above.

</details>

<a id="mod-beam2d-reissner-vectorized-torch-py"></a>

#### 📦 `beam2d_reissner_vectorized_torch.py`

Torch (CPU/GPU) version of the vectorised Reissner-beam force and tangent evaluation. Needs PyTorch.

Import: `fea_engine.beam2d_reissner_vectorized_torch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`internal_force_batched_torch(elem_coords_all, u_elem_all, mat, device='cpu', dtype=None)`** — Torch-vectorized, GPU-capable Beam2DReissner.internal_force(), batched across a leading n_elements axis.
- 🔧 **`tangent_stiffness_batched_torch(elem_coords_all, u_elem_all, mat, device='cpu', dtype=None)`** — Torch-vectorized Beam2DReissner.tangent_stiffness() -- same conventions as internal_force_batched_torch() above.
- 🔧 **`scatter_global_force_torch(fe, connectivity, dofs_per_node, n_dof, device='cpu')`** — Vectorized (no Python loop over elements) scatter-add of a stacked local-force array (n_elements, n_edof) into a global force vector.
- 🔧 **`assemble_internal_force_vectorized_torch(fesystem, u_global, mat, block_name=None, device='cpu', dtype=None)`** — Torch-vectorized, GPU-capable counterpart of beam2d_reissner_ vectorized.assemble_internal_force_vectorized(): same additive, opt-in, single-homogeneous-material-per-block scope and return-only convention (does not mutate fesystem), with a device= parameter.
- 🔧 **`assemble_tangent_stiffness_vectorized_torch(fesystem, u_global, mat, block_name=None, device='cpu', dtype=None, sparse=False)`** — Torch-vectorized, GPU-capable counterpart of beam2d_reissner_ vectorized.assemble_tangent_stiffness_vectorized() -- reuses vectorized_assembly.scatter_global_stiffness() VERBATIM.

</details>

<a id="mod-backend-dispatch-py"></a>

#### 📦 `backend_dispatch.py`

Chooses SciPy or torch for a given stiffness matrix (backend="auto") and prints the one-line solve diagnostic behind `solve_static(verbose=True)`.

Import: `fea_engine.backend_dispatch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`select_backend(Kff, device='cpu', dof_threshold=AUTO_DOF_THRESHOLD)`** — Decide "scipy" or "torch" for this specific `Kff`, and return a diagnostics dict describing why -- the actual content of the `verbose=True` one-liner `format_diagnostic_line()` prints.
- 🔧 **`format_diagnostic_line(diag)`** — The `verbose=True` one-line summary (`FESystem.solve_static(verbose=True)`), mirroring TensorMesh's own `[torch-sla] solve: n=..., nnz=..., dtype=..., device=..., symmetric=..., spd=..., backend=..., method=...` convention.

</details>

<a id="mod-torch-sparse-solver-py"></a>

#### 📦 `torch_sparse_solver.py`

Torch dense and sparse-CG static solves on CPU or GPU behind `FESystem(backend="torch")`.

Import: `fea_engine.torch_sparse_solver`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`torch_dense_solve(K, F, device='cpu', dtype=None)`** — Densify K (any SciPy-sparse or dense input) and solve via torch.linalg.solve() -- see this module's own docstring for when this is the right choice vs. torch_sparse_cg_solve().
- 🔧 **`torch_sparse_cg_solve(K, F, tol=1e-08, max_iter=None, device='cpu', dtype=None)`** — Jacobi-preconditioned Conjugate Gradient solve of K @ x = F on a genuine torch.sparse_csr_tensor: no densification, so this scales to the larger systems (Hex20/Tet10/graded meshes, see this module's own docstring) a dense path can't afford, and every matvec/dot/axpy runs GPU-resident when device="cuda".
- 🔧 **`fesystem_solve_static_torch(sysobj, method='cg', device='cpu', tol=1e-08, max_iter=None)`** — Drop-in alternative to FESystem.solve_static() (solver.py) that routes the SAME free-dof linear solve through PyTorch instead of SciPy: the concrete demonstration of "a GPU solve path ... without touching any element/assembly code" this module is built for: `sysobj`'s K/F are already fully assembled by the ordinary assemble_stiffness() (unchanged, SciPy/NumPy throughout) by the time this function is called; only the FINAL linear-algebra step is replaced.

</details>

<a id="mod-batch-py"></a>

#### 📦 `batch.py`

Run many independent jobs (parameter sweeps, load cases, datasets), serially or with a process or thread pool. Import it as `from fea_engine.batch import map as fe_map`; results keep the input order.

Import: `fea_engine.batch`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class BatchError(index, item, cause)`** (extends `RuntimeError`) — Raised by `map` (`on_error="raise"`) naming the failing item.
- 🔧 **`map(fn, items, n_jobs=1, backend='process', on_error='raise', progress=None)`** — Apply `fn` to every element of `items` and return the results in order.

</details>

<a id="mod-autograd-tangent-py"></a>

#### 📦 `autograd_tangent.py`

PyTorch-autograd tangent stiffnesses used to cross-check (or replace) hand-derived/finite-difference tangents of nonlinear elements. Use it to verify a new nonlinear element or to get exact tangents. Needs PyTorch.

Import: `fea_engine.autograd_tangent`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`tet4_neo_hookean_tangent_autograd(elem_coords, u_elem, mat)`** — Independent torch.autograd.grad tangent stiffness for Tet4NeoHookean, cross-checking Tet4NeoHookean.tangent_stiffness()'s existing central-finite-difference result (see that method's docstring for why FD was chosen there over a hand-derived analytic tangent).
- 🔧 **`tet10_solid_tl_tangent_autograd(elem_coords, u_elem, mat, formulation=None)`** — Independent torch.autograd.grad tangent stiffness for Tet10SolidTL, cross-checking its ANALYTIC tangent_stiffness() (added 2026-09-02, see that method's own docstring for the derivation this validates) as well as the KEPT complex-step reference (_tangent_stiffness_complex_step()): a third, independently-implemented method agreeing with both is stronger evidence than either alone.
- 🔧 **`tet4_neo_hookean_tangent_autograd_batched(elem_coords_batch, u_elem_batch, mat)`** — Batched counterpart to tet4_neo_hookean_tangent_autograd() above.
- 🔧 **`shell4_mitc_corotational_committed_tangent_autograd(elem_coords, u_elem, D, state, iter_state=None, formulation=None)`** — Independent torch.autograd.grad tangent stiffness for Shell4MITCCorotational's state=... path (elements/shells.py), cross-checking _tangent_stiffness_committed_complex_step()'s existing complex-step result.
- 🔧 **`beam2d_reissner_tangent_autograd(elem_coords, u_elem, mat, device='cpu')`** — Independent torch.autograd.grad tangent stiffness for Beam2DReissner, cross-checking its ANALYTIC tangent_stiffness().

</details>

<a id="mod-differentiable-py"></a>

#### 📦 `differentiable.py`

Differentiable-solver tools: adjoint (implicit-differentiation) solves and explicit residual-minimisation calibration of correction terms. Needs PyTorch.

Import: `fea_engine.differentiable`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 4 classes &nbsp;·&nbsp; 🔧 8 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🧱 **`class AdditiveCorrection()`** — Duck-typed protocol (not an ABC by inheritance requirement: matching this package's own established style; see the sibling rom_engine package's `nonlinear_rom.ReducedForceModel` for the same convention) for a trainable additive correction f_theta(u) inserted into FESystem's own nonlinear static residual: R(u) = F_ext - F_int(u) - f_theta(u) = 0: see this module's own docstring, "SIGN CONVENTION," for why the minus sign is the right translation of the source's R(w)+ f_theta(w)=0 into this package's F_ext-F_int=0 convention.
  - `.value(u_free)`
  - `.jacobian(u_free)`
- 🔧 **`corrected_residual(fesystem, u, mat, correction, F_ext=None, **kwargs)`** — R_free(u) = F_ext_free - F_int_free(u) - f_theta(u_free): the free-standing equivalent of nonlinear_solver.solve_nonlinear_ static()'s own `_residual()` closure, usable outside a Newton loop (calibrate_correction_explicit() below calls the F_int half of this directly).
- 🔧 **`corrected_tangent(fesystem, u, mat, correction, **kwargs)`** — K_eff = K_T(u) + d f_theta/du_free: the free-dof tangent Newton needs to stay consistent with corrected_residual() above: d/du of -f_theta(u) contributes +correction.jacobian(u_free) (two minus signs: R has a -f_theta term, and Newton solves -dR/du @ du = R, so d(-f_theta)/du flips sign twice back to +).
- 🔧 **`solve_nonlinear_static_corrected(fesystem, mat, correction=None, n_steps=10, tol=1e-08, max_iter=30, verbose=False, load_factors=None, **kwargs)`** — The concrete Newton driver for the additive correction: the SAME load-controlled incremental-Newton ladder as nonlinear_solver.solve_nonlinear_ static() (identical load_factors convention, identical commit_all_ states() call after every converged step), generalized to solve F_ext - F_int(u) - f_theta(u) = 0 at every step instead of F_ext - F_int(u) = 0.
- 🔧 **`calibrate_correction_explicit(fesystem, mat, correction, w_reference, F_ext=None, n_epochs=500, lr=0.01, optimizer_cls=None, verbose=False, **kwargs)`** — The cheap, lower-risk alternative to the implicit adjoint layer: when a full reference state w_m is already available (a finer-mesh solution, a full-field DIC/experimental measurement, or a high-fidelity ROM snapshot: w_reference here), calibrate correction.parameters() by minimizing ||F_ext - F_int(w_m) - f_theta(w_m)||^2 directly.
- 🧱 **`class ScalarFieldCorrection(n_free, init=0.0, dtype=None)`** (extends `AdditiveCorrection`) — Simplest possible trainable correction: one free trainable scalar per ACTIVE free dof, f_theta(u) = theta (a constant additive term, independent of u -- jacobian() is therefore exactly zero).
  - `.value(u_free)`
  - `.jacobian(u_free)`
  - `.torch_value(u_free_t)`
  - `.parameters()`
- 🧱 **`class MLPCorrection(n_free, hidden_sizes=(16, 16), feature_fn=None, seed=None, dtype=None)`** (extends `AdditiveCorrection`) — Local, feature-based trainable correction: a small shared- weight torch.nn MLP applied POINTWISE to each free dof's own scalar feature (u_free itself by default, or a caller-supplied feature_fn) -- f_theta(u)_i = MLP(phi(u)_i) -- matching the source's LOCAL correction form f(w, alpha_theta o phi(w)) (Eq. 2.1-2.14): every dof is corrected by the SAME small network applied to its own feature, not a network that reads the whole field (that would be the 'nonlocal' case, not implemented here -- a caller wanting that can supply a feature_fn that concatenates neighbor features, at the cost of a denser jacobian()).
  - `.torch_value(u_free_t)`
  - `.value(u_free)`
  - `.jacobian(u_free)`
  - `.parameters()`
- 🔧 **`adjoint_gradient(K_eff, grad_w, vjp_fn)`** — Shared numeric core of the whole-solver implicit-differentiation layer.
- 🔧 **`implicit_correction_solve(fesystem, mat, correction, F_ext=None, u0=None, tol=1e-08, max_iter=30)`** — Solve the corrected equilibrium `F_ext - F_int(w) - f_theta(w) = 0` with the NumPy Newton iteration, and return the free displacement as a torch tensor that can be differentiated with respect to the correction parameters.
- 🔧 **`mass_cholesky_factor(M_sub)`** — Cholesky factor N of a (symmetric positive definite) mass submatrix M_sub = N @ N.T (Saverio et al. 2026 Appendix C) -- the change-of-variables matrix behind MetricScaledField below.
- 🔧 **`metric_step_matches_euclidean_reparametrized_step(N, grad_theta, lr=0.1)`** — Decisive, torch-free identity check of MetricScaledField's whole point: ONE ordinary Euclidean gradient-descent step in the reparametrized coordinate theta_tilde = N^-1 @ theta (equivalently theta = N @ theta_tilde) is EXACTLY a mass-matrix-metric- preconditioned ("natural gradient") step in theta itself.
- 🧱 **`class MetricScaledField(n_field, M_sub, init=0.0, dtype=None)`** (extends `AdditiveCorrection`) — Wraps a plain per-dof/per-element scalar-field correction (theta itself, i.e. ScalarFieldCorrection's own shape) so its trainable parameter is theta_tilde = N^-1 @ theta rather than raw theta -- see mass_cholesky_factor()/metric_step_matches_euclidean_reparametrized _step() above for why a raw-Euclidean optimizer step on theta_tilde becomes a metric-consistent step on theta automatically, with NO change needed to the optimizer or training loop itself (the whole appeal of a change-of-variables fix over a custom optimizer).
  - `.value(u_free)`
  - `.jacobian(u_free)`
  - `.torch_value(u_free_t)`
  - `.parameters()`

</details>

<a id="mod-topopt-py"></a>

#### 📦 `topopt.py`

Density-based (SIMP) topology optimisation with an adjoint sensitivity and volume constraint. Needs PyTorch.

Import: `fea_engine.topopt`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 12 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`simp_scale(rho, p=3.0, rho_min=0.001)`** — Per-element SIMP stiffness scale factor: `s(rho) = rho_min + (1 - rho_min) * rho**p`.
- 🔧 **`simp_scale_grad(rho, p=3.0, rho_min=0.001)`** — d(simp_scale)/d(rho) = p * (1 - rho_min) * rho**(p-1) -- the closed-form derivative `compliance_sensitivity_closed_form()` uses directly (no autograd needed for this scalar 1-D function).
- 🔧 **`unit_stiffness_stack(fesystem, D, gauss_order=None)`** — The mesh-wide `(n_elements, n_edof, n_edof)` stiffness stack at `rho=1` everywhere: computed ONCE via (`MeshTransformation` + `tensorized_element_stiffness`), then reused (just rescaled per element, every OC iteration) by `assemble_K_from_scale()` below instead of ever reassembling from element geometry again.
- 🔧 **`assemble_K_from_scale(ke_unit, scale, connectivity, dofs_per_node, n_dof)`** — Global K(rho) via vectorized scatter, given the already-rescaled per-element stiffness stack `ke_unit * scale[:, None, None]` -- one call, no Python loop over elements.
- 🔧 **`solve_simp_equilibrium(ke_unit, connectivity, dofs_per_node, n_dof, free_dofs, F_ext, rho, p, rho_min)`** — K(rho) u = F_ext on the free dofs, via the SAME SPD-aware Cholesky-then-eigen dispatch `FESystem.solve_static()` itself uses: reused directly (both are `@staticmethod`), not reimplemented, since a SIMP density field genuinely can produce a near-singular Kff (a fully-void, disconnected region) that the existing fallback chain already knows how to handle safely.
- 🔧 **`compliance(F_ext, u_full)`** — C = F_ext . u -- the SIMP objective, a plain dot product (F_ext is zero at every free dof the load isn't applied to and u is zero at every fixed dof by construction, so this is exactly F^T u over the whole vector, no free/fixed split needed).
- 🔧 **`compliance_sensitivity_closed_form(ke_unit, connectivity, dofs_per_node, u_full, rho, p, rho_min)`** — dC/drho_e = -simp_scale_grad(rho_e) * u_e^T @ ke_unit_e @ u_e: the textbook self-adjoint compliance-sensitivity formula (e.g. Bendsoe & Sigmund 2003, Sec.1.3): for C = F^T u subject to K(rho)u=F with F independent of rho, the adjoint variable lam solving K^T lam = -F is EXACTLY lam = -u (K symmetric, K u = F => lam = -K^-1 F = -u, no extra solve needed), giving dC/drho_e = lam^T (dK_e/drho_e) u_e = -u_e^T (dK_e/drho_e) u_e directly.
- 🔧 **`compliance_sensitivity_via_adjoint(ke_unit, connectivity, dofs_per_node, n_dof, free_dofs, u_full, Kff, Ff, rho, p, rho_min)`** — The SAME dC/drho as compliance_sensitivity_closed_form(), computed instead through general machinery: differentiable.adjoint_gradient(K_eff, grad_w, vjp_fn): reused here EXACTLY as-is, with: K_eff = Kff (this problem is LINEAR, so the "corrected tangent" IS just the plain stiffness: no AdditiveCorrection/f_theta term needed, and none is constructed) grad_w = Ff (dC/du|_free, since C = F^T u is linear in u for fixed rho) vjp_fn(lam) = a genuine torch.autograd.grad vector-Jacobian product of rho -> (K(rho) @ u_full)[free_dofs], with u_full held CONSTANT (matching the implicit- function-theorem derivation adjoint_gradient()'s own docstring spells out: theta enters the root condition only through the "f_theta"-like term, here the whole K(rho)@u itself).
- 🔧 **`build_filter_weights(centroids, radius)`** — Sparse (dense-array-returned, meshes here are small) weight matrix `H[e,j] = max(0, radius - dist(e,j))` for every pair within `radius` -- Sigmund's original linear-decay filter kernel.
- 🔧 **`apply_sensitivity_filter(H, rho, dc, eps=1e-09)`** — Sigmund's original (1999/2001) heuristic sensitivity filter: `dc_tilde_e = (1 / (rho_e * sum_j H_ej)) * sum_j H_ej * rho_j * dc_j` -- damps checkerboarding without a separate density-filtering pass.
- 🔧 **`oc_update(rho, dc, volume_fraction, move=0.2, rho_min_bound=0.001, rho_max_bound=1.0, bisection_tol=0.0001, max_bisection_iter=100)`** — Classic Optimality-Criteria density update (Bendsoe 1995; Sigmund's "99 line" code): for a fixed trial Lagrange multiplier `lmid` on the volume constraint, rho_new_e = clip(rho_e * sqrt(-dc_e / lmid), rho_e-move, rho_e+move) clipped again to `[rho_min_bound, rho_max_bound]`, then `lmid` is bisected until `mean(rho_new) == volume_fraction` to within `bisection_tol`.
- 🔧 **`topology_optimize_compliance(fesystem, D, F_ext, volume_fraction, p=3.0, rho_min=0.001, move=0.2, n_iter=50, filter_radius=None, sensitivity='closed_form', rho_init=None, ...)`** — Full SIMP compliance-minimization loop: solve -> sensitivity -> (optional filter) -> Optimality-Criteria update -> repeat.

</details>

<a id="part3-rom"></a>

## 📉 `rom_engine` — reduced-order modeling

<a id="grp-rom-bases"></a>

### Bases and projection

<a id="mod-pod-py"></a>

#### 📦 `pod.py`

Proper orthogonal decomposition: `PodBasis` from a snapshot matrix (optionally mass-weighted), energy capture, projection/expansion, multi-field variants, and partitioned POD over domains and regimes.

Import: `rom_engine.pod`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🧱 **`class PodBasis()`** ★ — A POD basis extracted from a snapshot matrix, with either a Euclidean or mass-weighted inner product.
  - `.fit(snapshots, n_modes=None, energy_threshold=None, M=None)` — Extract the POD basis from a snapshot matrix.
  - `.energy_captured()` — Fraction of total snapshot 'energy' (sum of squared singular values) captured by the retained n_modes: a diagnostic for whether the truncation was reasonable, always computable even if fit() was called with an explicit n_modes rather than an energy_threshold.
  - `.orthonormality_error()` — max|V^T V - I| (standard) or max|V^T M V - I| (mass-weighted): should be at machine precision for any basis this class produced itself; a nonzero value on a basis assembled by hand elsewhere is a real warning sign before using it in galerkin.py (a non-orthonormal basis silently breaks the M-orthonormal-mode-shape identities galerkin.solve_modal() relies on).
  - `.project(x)` — Full-order state(s) -> reduced coordinates.
  - `.expand(q)` — Reduced coordinates -> full-order approximation.
  - `.reconstruction_error(snapshots, relative=True)` — ||X - V @ project(X)|| (Frobenius), optionally normalized by ||X||: the direct, model-agnostic measure of how much of the ORIGINAL snapshot set this truncated basis can reproduce; the Eckart-Young theorem guarantees this is the SMALLEST possible reconstruction error among all rank-n_modes subspaces, for standard POD in the Euclidean norm (and for mass-weighted POD in the M norm: see reconstruction_error's M-norm variant below if that distinction matters for a given check).
- 🔧 **`assemble_field_weight_matrix(n_dof, field_slices, field_grams, scale=1.0)`** ★ — Assemble a full (n_dof, n_dof) block-diagonal weighting/Gram matrix `W` for MultiFieldPOD out of one small per-field Gram matrix per field, scattered into that field's own DOF positions.
- 🔧 **`trapezoidal_field_gram(s, scale=1.0)`** ★ — A simple, FE-shape-function-free example of a per-field Gram matrix: the LUMPED (diagonal) composite-trapezoidal-rule integration weights for a field sampled at 1-D coordinates `s` -- i.e. the diagonal approximation to `integral phi_i(s) phi_j(s) ds` that treats each node's own contribution as independent of its neighbors' (exact for a piecewise-constant field centered on each node's own trapezoid panel; an approximation, not the exact consistent Gram, for a piecewise-linear field -- good enough for synthetic/example use and for cases where only a rough spatial weighting is available, but a real FE Gram matrix from `fea_engine` shape functions, fed through `assemble_field_weight_matrix`, is more accurate for production use).
- 🧱 **`class MultiFieldPOD(field_slices, W, sign_reference_field=0)`** ★ — Multi-field POD diagnostics on top of `PodBasis`, for snapshots whose state vector interleaves several physically DISTINCT fields (Georgiou 2005, Eqs. 6-19), for example a planar rod's axial displacement, transverse displacement and rotation, for any number of fields.
  - `.fit(snapshots, n_modes=None, energy_threshold=None, check_block_diagonal=True)` — Fit the underlying mass-weighted PodBasis (M=W) on RAW (not mean-subtracted) snapshots, then compute every multi-field diagnostic on top of it.
  - `.reconstruct_field(field_index, Q=None)` — Field-separated reconstruction: the time history of just ONE field, reconstructed from POD amplitudes: e.g. pull out just the transverse-displacement time history for plotting, without the axial/rotation components cluttering the array.
- 🧱 **`class PartitionedPodBasis()`** ★ — Separate POD bases for row blocks (domains) and column blocks (regimes, in order) of one snapshot matrix, combined into one orthonormal, domain-block-diagonal basis (Oliver et al. 2017, Section 3.2.2, Eqs. 36-47): per domain, each regime's snapshots are projected onto the orthogonal complement of the earlier regimes' basis, then reduced by SVD.
  - `.fit(snapshots, domains=None, regimes=None, n_modes=None, energy_threshold=None, weights=None, rank_tol=1e-10, cover_rows=True)` — Truncation per block (number, or dict keyed by (domain, regime), domain, regime, "default"); optional positive per-row weights.
  - `.project(x)`, `.expand(q)`, `.orthonormality_error()`, `.block(domain, regime)`, `.summary()` — Projection V^T W x, expansion, check, one block's columns, text summary.
  - `.reconstruction_error(snapshots, relative=True, by=None)` — Weighted Frobenius error, overall or per domain / per regime.

</details>

<a id="mod-galerkin-py"></a>

#### 📦 `galerkin.py`

Galerkin (projection) reduced model: project K, M, F onto a basis and solve static, modal and transient problems in reduced space.

Import: `rom_engine.galerkin`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class GalerkinROM(basis)`** ★ — Dense or scipy sparse matrices. A reduced-order model built by Galerkin-projecting a full-order linear system onto a fixed basis V.
  - `.project_matrix(A)` — V^T A V -- the reduced counterpart of a full (n_dof, n_dof) matrix (stiffness, mass, damping,...).
  - `.project_vector(b)` — V^T b -- the reduced counterpart of a full (n_dof,) or (n_dof, k) load/right-hand-side vector (or batch of vectors).
  - `.expand(q)` — V @ q -- reduced coordinates back to a full-order approximation.
  - `.reduce_system(K, M=None, F=None)` — Project the given full-order matrices/vector once and cache the results as K_r/M_r/F_r, so repeated solve_static()/ solve_modal() calls (e.g. under a load sweep, with F changing but K/M fixed) don't re-project K/M every time.
  - `.solve_static(F=None)` — Solve K_r q = F_r (F_r from the argument if given, else the cached one from reduce_system()) and expand back to full coordinates.
  - `.solve_modal(n_modes=None)` — Reduced generalized eigenproblem K_r phi = omega^2 M_r phi: the SAME calculation solve_modal() on a full FESystem would do, just on the tiny (n_modes, n_modes) reduced system instead of the full (n_dof, n_dof) one. If the basis V spans (close to) the true low-frequency eigenspace, these frequencies should closely match the full-order model's own low modes: exactly the convergence check this module's test suite runs against fea_engine's own solve_modal().

</details>

<a id="mod-affine-py"></a>

#### 📦 `affine.py`

Offline/online split for parameter-dependent matrices K(mu) = sum theta_i(mu) K_i: project the components once, reassemble the small reduced matrix for each new parameter. The core of fast parameter sweeps.

Import: `rom_engine.affine`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class AffineDecomposition(components, theta_func)`** ★ — Dense or scipy sparse components. A parameter-independent affine decomposition of a system matrix (or several -- e.g. stiffness AND mass, if both are affine in the parameters), with an offline projection step for fast reduced online queries.
  - `.assemble(mu)` — theta_1(mu)\*K_1 + ... + theta_Q(mu)\*K_Q, full (n_dof, n_dof).
  - `.project(basis)` — Project every component matrix onto a reduced basis ONCE -- the offline step that makes assemble_reduced() cheap.
  - `.assemble_action(mu, q)` — A(mu) @ V @ q, i.e. the full-order EFFECT of applying the full operator to an already-reduced state q: WITHOUT ever forming the full (n_dof, n_dof) A(mu) matrix explicitly.
  - `.assemble_reduced(mu)` — theta_1(mu)\*K_1,r + ... + theta_Q(mu)\*K_Q,r, the tiny (n_modes, n_modes) reduced matrix: the fast ONLINE query.
  - `.solve_reduced(mu, F_r)` — Convenience: assemble_reduced(mu) and directly solve K_r(mu) q = F_r for q, the single most common online query (a parametric static solve).

</details>

<a id="mod-sampling-py"></a>

#### 📦 `sampling.py`

Optimal Latin Hypercube design of experiments for choosing training parameters.

Import: `rom_engine.sampling`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`optimal_lhs(n_samples, n_dims, criterion='maximin', n_iter=200, rng=None)`** ★ — General-purpose Optimal Latin Hypercube Sampling design in [0, 1]^n_dims.
- 🔧 **`modal_force_samples(basis_freqs_hz, mode_shape_peaks, target_fracs, reference_scale, n_samples, rng=None)`** ★ — Eq. 16-17 / 46-47 of the reference paper, generalized: OLHS- samples a per-mode target peak displacement within a fraction range of a caller-supplied reference length scale, then converts each sampled displacement target into the per-mode FORCE-scale factor `f_hat_r` the `AppliedLoadStrategy` (ICE / Shi & Mei training-load convention) needs: Q_max_r = a_r * reference_scale_r (a_r in [frac_min_r, frac_max_r], OLHS-sampled) f_hat_r = (Q_max_r / phi_r_max) * lambda_r^2 where `lambda_r = (2*pi*basis_freqs_hz[r])^2` is the retained mode's squared natural frequency (rad/s) and `phi_r_max = mode_shape_peaks[r]` is that mode's own peak (max-abs) shape component -- the normalization of He et al. 2023, so `Q_max_r` is exactly the requested modal PEAK displacement, not a dimensionless quantity.

</details>

<a id="grp-rom-linear"></a>

### Linear reduction, frequency response and bounds

<a id="mod-frequency-py"></a>

#### 📦 `frequency.py`

Frequency-domain ROM: modal/POD projection of the dynamic stiffness, frequency response, residual norms for error estimation.

Import: `rom_engine.frequency`.

<details open markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🧱 **`class FrequencyROM(components, theta_func, basis)`** ★ — An intrusive reduced-order model of A(omega) = -omega^2\*M + i\*omega\*C + K, built by composing affine.AffineDecomposition (for the {M, C, K} affine-in-omega structure) with galerkin.GalerkinROM (for projecting loads and expanding solutions).
  - `FrequencyROM.from_MCK(M, K, basis, C=None, rayleigh=None)` — Build a FrequencyROM directly from mass/stiffness (and, optionally, damping) matrices -- the usual entry point.
  - `.solve(omega, F_r)` — Solve the reduced system A_r(omega) q = F_r for q, at one frequency.
  - `.frequency_response(omega_array, F, output_dofs=None)` — Sweep omega_array, returning the FULL-order (expanded) response at each frequency -- the main "many-query" entry point this whole module exists for.
  - `.residual_norm(omega, F)` — The EXACT full-order residual norm ||F - A(omega) @ (V @ q)|| of the expanded reduced solution at this omega: computed EFFICIENTLY, in O(Q * n_dof * n_modes), via AffineDecomposition.assemble_action() rather than O(n_dof^2) via assemble(). Since n_modes << n_dof for any basis worth reducing to, this is cheap enough to call many times inside a greedy training loop's inner sweep over candidate frequencies: the use case error_estimate() (below) was originally too slow for.
  - `.error_estimate(omega, F)` — Backward-compatible alias for residual_norm(): kept under its original name since it predates residual_norm() and existing callers/docs refer to it, but now backed by the efficient O(Q\*n_dof\*n_modes) implementation instead of the original O(n_dof^2) one (same value, computed differently: see residual_norm()'s docstring for the full explanation, including why this is an ESTIMATE, not a certified BOUND).
  - `.hierarchical_error_indicator(omega, F, comparison_rom)` — ||self.frequency_response([omega], F) - comparison_rom.frequency_response([omega], F)||: the DISAGREEMENT between this ROM and a second FrequencyROM (same M, K, C; a DIFFERENT basis) at this omega, used as a practical error indicator that needs no coercivity constant at all).
- 🔧 **`build_pod_basis_from_frf_snapshots(training_omegas, M, K, F, C=None, n_modes=None, energy_threshold=None, *, real=False, components=None, theta_func=None)`** ★ — Full-order-solve A(omega) x = F at each of a handful of TRAINING frequencies and POD the resulting (complex) snapshot matrix: an alternative to a modal (undamped-eigenmode) basis for FrequencyROM, better suited to capturing the actual load-dependent response shape near resonance (the applied POD- FRF literature reports this outperforming plain modal truncation once enough accuracy is demanded).
- 🔧 **`solve_frequencies(omegas, components, theta_func, F)`** ★ — Full-order solutions of A(omega) x = F as columns, one (sparse) factorisation per frequency, one or several loads.
- 🔧 **`real_columns(S)`** ★ — Real and imaginary part of complex columns as real columns of unit length.

- 🔧 **`sparse_factor(A)`** — Sparse LU factorisation for a matrix with a symmetric pattern, as a stiffness matrix has. Pivots stay on the diagonal, with minimum-degree ordering of `A + A.T`.

</details>

<a id="mod-greedy-py"></a>

#### 📦 `greedy.py`

Weak-greedy selection of frequency samples to train a frequency-response basis cheaply.

Import: `rom_engine.greedy`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🔧 **`greedy_train_frequency_basis(training_omegas, M, K, F, C=None, rayleigh=None, n_seed=3, tol=0.0001, max_modes=30, *, real=False, indicator="hierarchical", K_ref=None, components=None, theta_func=None)`** ★ — Weak-greedy construction of a POD-on-FRF-snapshots basis for FrequencyROM. `indicator="residual"` uses the residual in the energy norm of `K_ref`, close to the relative error; dense or sparse matrices, frequency-dependent stiffness.

</details>

<a id="mod-energy-bound-py"></a>

#### 📦 `energy_bound.py`

Residual and certified error bound of a frequency-domain reduced model in the energy norm.

Import: `rom_engine.energy_bound`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class EnergyErrorBound(components, theta_func, basis, F, K_ref, modes=None, omega_next=None, factor=None)`** ★ — Reduced model of A(omega) x = F, A = sum of theta_q(omega) A_q, with its error in the energy norm. A bound needs all modes of (K_ref, M) below `omega_next`.
  - `.solve(omega)` — Coefficients of the reduced solution; the full one is `.V @ q`.
  - `.response(omegas, output)` — One or several outputs c^T x over the frequency.
  - `.energy(omega)` — Energy norm of the reduced solution.
  - `.residual(omega)` — Dual norm of the residual, an estimate of the error.
  - `.bound(omega)` — Upper bound of the error; `inf` where its conditions do not hold.
- 🔧 **`energy_orthonormal(S, K, against=None, tol=1e-10)`** ★ — Columns orthonormal in the inner product of K.

</details>

<a id="mod-scm-py"></a>

#### 📦 `scm.py`

Successive Constraint Method style certified lower bound on the smallest singular value of the dynamic stiffness, turning a residual into a rigorous error bound.

Import: `rom_engine.scm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class SingularValueLowerBound(components, theta_func)`** ★ — A certified, Lipschitz-perturbation-based lower bound on sigma_min(A(omega)) for an affine A(omega) = sum_q theta_q(omega) A_q.
  - `SingularValueLowerBound.from_affine(affine)` — Build directly from an already-constructed affine.AffineDecomposition (e.g. rom.affine on a FrequencyROM): reuses its components/theta_func rather than requiring the caller to pass them again.
  - `.add_reference(omega)` — Full-order-compute the TRUE sigma_min(A(omega)) at this omega (one O(n_dof^3) SVD) and store it as a reference point for lower_bound()/upper_bound() at OTHER, nearby omegas. Returns the computed sigma_min, in case the caller wants it directly too.
  - `.lower_bound(omega)` — max_j [ sigma_min(A(omega_j)) - sum_q |theta_q(omega) - theta_q(omega_j)| * ||A_q||_2 ], clipped at 0 (sigma_min is never negative, so 0 is always a trivially valid, if uninformative, lower bound). RIGOROUS for any set of references with correctly computed sigma_min: more references (spread appropriately, see greedy_train() below) only ever TIGHTEN this, never invalidate it.
  - `.upper_bound(omega)` — min_j [ sigma_min(A(omega_j)) + sum_q |theta_q(omega) - theta_q(omega_j)| * ||A_q||_2 ]: the mirror-image bound from the SAME Lipschitz fact, used only to drive greedy reference selection (the gap upper_bound - lower_bound is a cheap, rigorous indicator of how much a NEW reference point could possibly help at this omega: unlike frequency.py's hierarchical indicator, this gap is itself certified, not a heuristic).
  - `.greedy_train(candidate_omegas, tol=0.05, max_references=15, seed_omega=None)` — Adaptively add reference points where the CERTIFIED gap (upper_bound - lower_bound) is currently largest, i.e. where the bound is least informative: directly analogous to greedy.greedy_train_frequency_basis()'s selection logic, but driven by a rigorous gap instead of a heuristic indicator, since that gap is available here for free from the same Lipschitz argument the bounds themselves use.
- 🔧 **`certified_error_bound(rom, scm_bound, omega, F)`** ★ — ||x_true(omega) - x_ROM(omega)|| <= residual_norm(omega) / sigma_min(A(omega)), evaluated with scm_bound's RIGOROUS lower bound on sigma_min(A(omega)) in place of the true (expensive) value: the one genuinely CERTIFIED bound in this package (every other error signal: error_estimate()/residual_norm(), hierarchical_error_indicator(): is explicitly an estimate or indicator, not a bound; see their docstrings).

</details>

<a id="mod-scm-lp-py"></a>

#### 📦 `scm_lp.py`

Classical SCM with an online linear program for the certified lower bound.

Import: `rom_engine.scm_lp`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class LPSingularValueLowerBound(components, theta_func)`** ★ — A certified lower bound on sigma_min(A(omega)) for an affine A(omega) = sum_q theta_q(omega) A_q, computed via the genuine classical Successive Constraint Method's online linear program.
  - `LPSingularValueLowerBound.from_affine(affine)` — Build directly from an already-constructed affine.AffineDecomposition (e.g. rom.affine on a FrequencyROM): reuses its components/theta_func rather than requiring the caller to pass them again.
  - `.add_reference(omega)` — Full-order-compute the TRUE lambda_min(A(omega)^H A(omega)) = sigma_min(A(omega))^2 at this omega and store it (plus c(omega)) as a reference/control point for lower_bound()'s LP at OTHER omegas. Returns the true sigma_min(A(omega)) directly, for parity with scm.SingularValueLowerBound.add_reference().
  - `.lower_bound(omega)` — sqrt(max(0, LP optimum)), where the LP minimizes sum_t c_t(omega) y_t subject to the box bounds (valid for ANY unit vector) and, for every stored reference omega_j, sum_pq c_pq(omega_j) y_pq >= alpha_j (valid because a Rayleigh quotient at operator j can never undercut operator j's own smallest eigenvalue): the genuine classical SCM online LP (see module docstring).
  - `.upper_bound(omega)` — A companion upper bound, via a closed-form (NOT LP-based) box-only maximization: sum_pq c_pq(omega) * (y_max_pq if c_pq(omega) >= 0 else y_min_pq).
  - `.greedy_train(candidate_omegas, tol=0.05, max_references=15, seed_omega=None)` — Adaptively add reference points where the certified gap (upper_bound - lower_bound) is currently largest: see scm.SingularValueLowerBound.greedy_train()'s docstring, which this mirrors exactly (same stopping rule, same history format), for direct comparability between the two bounds' greedy runs on the same candidate pool.
- 🔧 **`certified_error_bound(rom, scm_bound, omega, F)`** ★ — ||x_true(omega) - x_ROM(omega)|| <= residual_norm(omega) / sigma_min(A(omega)), evaluated with an LPSingularValueLowerBound's RIGOROUS lower bound on sigma_min(A(omega)): the LP-based analogue of scm.certified_error_bound(), identical in structure (only the bound source differs), so the two can be compared directly on the same (rom, omega, F).

</details>

<a id="mod-stored-outputs-py"></a>

#### 📦 `stored_outputs.py`

Stresses, reactions and other linear results of a reduced model without returning to the full mesh.

Import: `rom_engine.stored_outputs`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class StoredOutputs(basis, maps, theta_func=None)`** ★ — Outputs y = sum of theta_q(mu) Y_q V q with the products Y_q V stored once. `maps`: matrices or linear functions of a displacement vector, one per term. Call with `(mu, q)`.
- 🔧 **`von_mises_plane_stress(s)`** ★ — Von Mises stress from components (xx, yy, xy).

</details>

<a id="mod-metrics-py"></a>

#### 📦 `metrics.py`

Method-independent error and comparison metrics between full and reduced results.

Import: `rom_engine.metrics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`modal_assurance_criterion(phi1, phi2)`** ★ — Modal Assurance Criterion (MAC) between two (possibly complex) mode-shape vectors.
- 🔧 **`r_squared(y_true, y_pred)`** ★ — Coefficient of determination (Eq. 18 of He et al. 2023)

</details>

<a id="mod-validation-py"></a>

#### 📦 `validation.py`

One method-agnostic way to validate any reduced model against the full-order one: error report, timing and speed-up, convergence study and basis-size selection; model-design tools after Oliver et al. 2017, Section 5 (a-priori projection error, time-integrated error, hyper-reduction curve, error plateau, design abacus).

Import: `rom_engine.validation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 6 functions</summary>

- 🧱 **`class ValidationReport(errors: np.ndarray, norm: str, tol: float, t_fom: float, t_rom: float, worst_index: int, extra: dict)`** ★
  - 🏷️ `.mean` *(property)\*
  - 🏷️ `.median` *(property)\*
  - 🏷️ `.max` *(property)\*
  - 🏷️ `.speedup` *(property)\*
  - 🏷️ `.passed` *(property)\*
  - `.summary()`
  - `.as_table()`
- 🔧 **`validate_rom(rom_predict, fom_predict, test_inputs, tol=None, norm='rel_l2', timing=True)`** ★ — Compare a reduced predictor with the full-order predictor over held-out inputs.
- 🔧 **`convergence_study(build_rom, sizes, fom_predict, test_inputs, norm='rel_l2', timing=False)`** ★ — Error versus reduced size (modes, or integration points with the modes fixed); with `timing=True` also the speed-up per size. `norm` also accepts `'rel_time'` (time-integrated error).
- 🔧 **`select_basis_size(study, tol, use='max')`** ★ — Smallest size in a `convergence_study` whose error (`use` = 'max' or 'mean') is <= tol.

- 🔧 **`effective_speedup(n_queries, t_online, t_offline, t_full)`** ★ — Effective speed-up SP_M = (M t_online + t_offline) -> M t_full / (M t_online + t_offline): the offline (training, basis and hyper-reduction) cost is charged against the M online queries, so a ROM that is fast per query but expensive to build is not credited with its raw per-query ratio.
- 🔧 **`break_even_queries(t_online, t_offline, t_full)`** ★ — Smallest number of queries at which the ROM (online + offline) is cheaper than the full model; None if the ROM is not faster per query.
- 🔧 **`compare_bases(bases, fom_predict, make_predictor, test_inputs, offline_times=None, norm='rel_l2', n_queries=None)`** ★ — Compare several reduced bases (or any reduced models) on the SAME held-out inputs.
- 🔧 **`apriori_projection_error(snapshots, basis, sizes=None, weights=None, M=None, rows=None)`** ★ — Per-snapshot error of the orthogonal projection onto the first n basis vectors, maximum and mean over the snapshots (Oliver et al. 2017, Eqs. 69-70); inner product from `weights`, `M` or the basis itself; optional per-row-block errors.
- 🔧 **`time_integrated_error(y_rom, y_ref, t=None)`** ★ — `int ||y_rom - y_ref|| dt / int ||y_ref|| dt` by the trapezoidal rule, axis 0 time (Eq. 71).
- 🔧 **`hyper_reduction_curve(G, b, tolerances, solver=None)`** ★ — Selected points and training residual `||G w - b|| / ||b||` per tolerance; `solver(G, b, tol) -> (w, info)`, default `ecsw_weights`.
- 🔧 **`plateau_size(study, use='max', rel_band=0.1, min_in_band=2)`** ★ — Smallest tested size from which the error stays within `(1 + rel_band)` of its minimum ("Optimal Quadrature Number"); `confirmed` when the plateau holds over at least `min_in_band` sizes.
- 🔧 **`design_abacus(mode_study, point_studies, tol, use='max', rel_band=0.1)`** ★ — Admissible error -> smallest mode count -> point study at the smallest studied mode count above it -> smallest point count meeting `tol`, its speed-up and the plateau (Section 5.3). Never extrapolates.

</details>

<a id="mod-linear-dynamics-py"></a>

#### 📦 `linear_dynamics.py`

Time-domain response of linear full or reduced systems: Newmark-beta, exact modal superposition, and a transient wrapper for `GalerkinROM`.

Import: `rom_engine.linear_dynamics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`newmark_linear(M, C, K, load, dt, n_steps, q0=None, v0=None, beta=0.25, gamma=0.5)`** ★ — Newmark-beta integration of M q'' + C q' + K q = F(t).
- 🔧 **`piecewise_linear_exact(A, B, U, dt, x0)`** ★ — Exact solution of x' = A x + B u(t) at t_k = k dt, for u linear between the samples U[k].
- 🔧 **`modal_superposition(K, M, load, dt, n_steps, n_modes, zeta=0.0, rayleigh=None, u0=None, v0=None)`** ★ — Modal-superposition transient with exact modal integration.
- 🔧 **`galerkin_transient(rom, load, dt, n_steps, C=None, M=None, u0=None, v0=None, beta=0.25, gamma=0.5)`** ★ — Newmark on the reduced matrices of a `GalerkinROM` (built with `reduce_system(K, M, F)`).

</details>

<a id="mod-random-vibration-py"></a>

#### 📦 `random_vibration.py`

Random-vibration (PSD) response computed on a frequency-domain ROM.

Import: `rom_engine.random_vibration`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`psd_response(rom_freq, freqs_hz, psd_input, F0_pattern, output_dofs)`** ★ — Random-vibration (PSD) response of a FrequencyROM, at one or several output DOFs.
- 🔧 **`band_limited_gaussian_time_history(n_samples, dt, f_max, rms, rng=None)`** ★ — A band-limited (0 to `f_max` Hz), Gaussian-random, time-domain forcing signal -- the driving input Hollkamp & Gordon (2008)'s dynamic-response reproduction needs (Sec. 4, a band-limited random pressure driving both the full FOM and the trained ROM identically so their transient responses are directly comparable), and a standing need for ANY random-vibration time-domain simulation this package's PSD-domain `psd_response()` above doesn't itself produce (that function stays in the frequency domain on purpose; this one is the time-domain counterpart when a caller needs an actual signal to integrate a nonlinear transient driver with, not just a PSD envelope).

</details>

<a id="grp-rom-control"></a>

### Systems and control

<a id="mod-state-space-py"></a>

#### 📦 `state_space.py`

Convert a second-order structural system (M, C, K, B, C_out) to first-order state-space form.

Import: `rom_engine.state_space`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class StateSpaceSystem(A, B, Cout, E=None, n_dof=None)`** ★ — A first-order state-space realization of a second-order structural model.
  - 🏷️ `.n_state` *(property)\*
  - 🏷️ `.n_in` *(property)\*
  - 🏷️ `.n_out` *(property)\*
  - 🏷️ `.form` *(property)\*
- 🔧 **`to_state_space(M, K, C=None, B=None, Cout=None, form='E')`** ★ — Build a StateSpaceSystem from second-order (M, K[, C]) matrices and (optional) input/output maps.

</details>

<a id="mod-balanced-truncation-py"></a>

#### 📦 `balanced_truncation.py`

Balanced truncation (plain, frequency-weighted, singular-perturbation) for state-space model reduction with an H-infinity error bound. Works on first-order state-space form.

Import: `rom_engine.balanced_truncation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`controllability_gramian(A, B, backend='numpy', device='cpu')`** ★ — Solve A P + P A^T + B B^T = 0 for P.
- 🔧 **`observability_gramian(A, Cout, backend='numpy', device='cpu')`** ★ — Solve A^T Q + Q A + Cout^T Cout = 0 for Q -- the dual of controllability_gramian(), same solver dispatch, same backend=/ device= convention, same A-must-be-stable requirement.
- 🔧 **`hankel_singular_values(A, B, Cout, return_transform=False, backend='numpy', device='cpu')`** ★ — The system's Hankel singular values, via the square-root method (`_balance_from_gramians()`, fed the plain, unweighted controllability/ observability Gramians: see `frequency_weighted_hankel_singular_values()` for the Enns frequency-weighted generalization of this same balancing step).
- 🔧 **`lowpass_weight(wc)`** ★ — A first-order low-pass SISO weight W(s) = wc / (s + wc), in controllable canonical form, DC gain 1: a convenience for frequency_weighted_gramians()/FrequencyWeightedBalancedTruncationROM's Wi/Wo arguments when the goal is "emphasize accuracy below this frequency", without hand-deriving a state-space realization.
- 🔧 **`bandpass_weight(omega_n, zeta=0.1)`** ★ — A second-order bandpass SISO weight W(s) = 2\*zeta\*omega_n\*s / (s^2 + 2\*zeta\*omega_n\*s + omega_n^2), peaking at s=i\*omega_n, in controllable canonical form -- a convenience for emphasizing balanced-truncation accuracy near a specific frequency of interest (e.g. a structural resonance), the more structurally relevant case than lowpass_weight() for this package.
- 🔧 **`frequency_weighted_gramians(A, B, Cout, Wi=None, Wo=None, backend='numpy', device='cpu')`** ★ — Enns (1984) frequency-weighted controllability/observability Gramians, restricted to the plant's own n states -- see module docstring / docs/classical_mor_roadmap.md Section 10 for the cascade-system derivation.
- 🔧 **`frequency_weighted_hankel_singular_values(A, B, Cout, Wi=None, Wo=None, return_transform=False, backend='numpy', device='cpu')`** ★ — The Enns frequency-weighted analogue of hankel_singular_values() -- same `_balance_from_gramians()` step, fed `frequency_weighted_gramians()`'s Pw/Qw instead of the plain Gramians.
- 🧱 **`class BalancedTruncationROM(ss, hsv, T, Tinv, r)`** ★ — A reduced-order model built by balancing then truncating a stable first-order state-space realization.
  - `BalancedTruncationROM.from_MCK(M, K, B, Cout, C=None, r=10, backend='numpy', device='cpu')` — Build a BalancedTruncationROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus an input map B and output map Cout: mirrors krylov.KrylovROM.from_MCK / frequency.FrequencyROM.from_MCK's convention.
  - `.transfer_function(s)` — H_r(s) = Cout_r (s\*I - A_r)^-1 B_r.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array: same convention and return-shape rule as krylov.KrylovROM.frequency_response() (squeezed to a 1-D complex array for a SISO port), directly comparable to it and to a full-order fea_engine solve_harmonic() trace at the same port.
  - `.h_infinity_error_bound()` — 2 * sum(discarded Hankel singular values) -- the classical a priori H-infinity error bound (eq.
  - `.is_stable()` — True iff every pole of the reduced model has negative real part.
- 🧱 **`class SingularPerturbationROM(ss, hsv, T, Tinv, r)`** ★ — Singular perturbation approximation (SPA; Liu & Anderson 1989, "Singular perturbation approximation of balanced systems": also called "residualization", e.g. Antoulas, *Approximation of Large-Scale Dynamical Systems*, Ch.
  - `SingularPerturbationROM.from_MCK(M, K, B, Cout, C=None, r=10, backend='numpy', device='cpu')` — Build a SingularPerturbationROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus an input map B and output map Cout: identical signature to BalancedTruncationROM.from_MCK (including backend=/device=), for direct side-by-side use.
  - `.transfer_function(s)` — H_r(s) = Cout_r (s\*I - A_r)^-1 B_r + D_r.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array: same convention and return-shape rule as BalancedTruncationROM.frequency_response()/ krylov.KrylovROM.frequency_response().
  - `.h_infinity_error_bound()` — 2 * sum(discarded Hankel singular values): the SAME formula, and the SAME theorem (Liu & Anderson 1989 prove SPA shares BT's a priori H-infinity error bound), as BalancedTruncationROM.h_infinity_error_bound().
  - `.is_stable()` — True iff every pole of the reduced model has negative real part.
- 🧱 **`class FrequencyWeightedBalancedTruncationROM(ss, hsv, T, Tinv, r, Wi=None, Wo=None)`** ★ — Frequency-weighted balanced truncation (Enns 1984, "Model reduction with balanced realizations: An error bound and a frequency weighted generalization"). The derivation is summarized in this docstring.
  - `FrequencyWeightedBalancedTruncationROM.from_MCK(M, K, B, Cout, C=None, r=10, Wi=None, Wo=None, backend='numpy', device='cpu')` — Build a FrequencyWeightedBalancedTruncationROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus an input map B and output map Cout: same signature as BalancedTruncationROM.from_MCK, plus the Wi/Wo weight arguments (see lowpass_weight()/bandpass_weight() for convenience constructors, or module docstring for the raw (Aw, Bw, Cw, Dw) tuple convention).
  - `.transfer_function(s)` — H_r(s) = Cout_r (s\*I - A_r)^-1 B_r.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array -- same convention and return-shape rule as BalancedTruncationROM.frequency_response().
  - `.is_stable()` — True iff every pole of the reduced model has negative real part.

</details>

<a id="mod-krylov-py"></a>

#### 📦 `krylov.py`

Krylov / moment-matching model reduction (one-sided and two-sided) around an expansion frequency.

Import: `rom_engine.krylov`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`arnoldi_basis(A, E, B, k, s0=0.0, tol=1e-12)`** ★ — Orthonormal (modified Gram-Schmidt) basis of the order-k block Krylov subspace K_k((A - s0\*E)^-1 E, (A - s0\*E)^-1 B), built from ONE LU factorization of (A - s0\*E) (sparse if A and E are), reused for every iteration (each new "generation" of directions costs one E-multiply plus one triangular back-substitution per column, not a fresh solve).
- 🔧 **`two_sided_arnoldi_bases(A, E, B, Cout, k, s0=0.0, tol=1e-12, cond_tol=1000000000000.0)`** ★ — Build a biorthogonalized pair of Krylov bases (V, W) for TWO-SIDED (Petrov-Galerkin) moment matching
- 🧱 **`class KrylovROM(ss, V, s0, W=None)`** ★ — A Krylov-subspace moment-matching ROM -- one-sided (Galerkin) by default, or two-sided (Petrov-Galerkin, matching roughly twice as many moments from the same basis size) if built with from_MCK(..., two_sided=True).
  - 🏷️ `.two_sided` *(property)\*
  - `KrylovROM.from_MCK(M, K, B, Cout, C=None, s0=0.0, k=10, two_sided=False)` — Build a KrylovROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus an input map B and output map Cout: the usual entry point, mirroring frequency.FrequencyROM.from_MCK's convention.
  - `.transfer_function(s)` — H_r(s) = Cout_r (s\*E_r - A_r)^-1 B_r, the reduced model's own transfer function, at one (possibly complex) frequency s.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array: the reduced model's harmonic transfer function, directly comparable to a full-order model's own solve_harmonic()/solve_frequency_sweep() output at the SAME output DOF(s), for a unit-amplitude input at the SAME input DOF(s) B selects.
  - `.is_stable()` — True iff every pole of the REDUCED model (generalized eigenvalues of (A_r, E_r)) has negative real part.

</details>

<a id="mod-soar-py"></a>

#### 📦 `soar.py`

Second-order Arnoldi (SOAR) moment-matching ROM that keeps the second-order (M, C, K) structure.

Import: `rom_engine.soar`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🔧 **`soar_basis(M, K, B, k, C=None, s0=0.0, tol=1e-12, max_generations=None)`** ★ — Orthonormal (n_dof, k') basis (k' <= k) of the order-k second-order Krylov subspace spanned by r_1=K0^-1 B, r_j = A1 r_{j-1} + A2 r_{j-2}: see module docstring for the derivation of A1, A2, K0, and for why the raw (pre-orthogonalization) sequence, not the orthonormal basis itself, must drive the recurrence.
- 🔧 **`undamped_krylov_basis(M, K, B, k, s0=0.0, tol=1e-12)`** ★ — Second-order Krylov vectors of the structure without damping (`K^-1 B`, `K^-1 M K^-1 B`, ...), orthonormal; better than `soar_basis` for light or Rayleigh damping. Use it through `SOARROM.from_MCK(..., basis="undamped")`. Sparse or dense matrices.
- 🧱 **`class SOARROM(M, C, K, B, Cout, V, s0)`** ★ — A SOAR second-order-structure-preserving Krylov moment-matching ROM.
  - `SOARROM.from_MCK(M, K, B, Cout, C=None, s0=0.0, k=10, tol=1e-12)` — Build a SOARROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus an input map B and output map Cout -- mirrors krylov.KrylovROM.from_MCK's convention, EXCEPT k here means second-order (n_dof-sized) reduced states, not first-order (2\*n_dof-sized) ones -- a fair "same total state count" comparison against KrylovROM is SOARROM(k=k) vs. KrylovROM(k=2\*k), not the same raw k on both (see module docstring).
  - `.transfer_function(s)` — H_r(s) = Cout_r (s^2\*M_r + s\*C_r + K_r)^-1 B_r, the reduced model's own SECOND-ORDER transfer function, at one (possibly complex) frequency s.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array: directly comparable to a full-order model's own solve_harmonic()/solve_frequency_sweep() output at the SAME output DOF(s), for a unit-amplitude input at the SAME input DOF(s) B selects.
  - `.is_stable()` — True iff every pole of the REDUCED quadratic eigenvalue problem det(s^2\*M_r + s\*C_r + K_r)=0 has negative real part, found by linearizing ONLY the small already-reduced (k x k) pencil to a cheap 2k x 2k first-order generalized eigenproblem: NOT the full-order 2\*n_dof linearization SOAR exists to avoid; k is small by construction, so this costs nothing like what avoiding first-order form at full order saves.

</details>

<a id="mod-hankel-norm-py"></a>

#### 📦 `hankel_norm.py`

Optimal Hankel-norm approximation (best reduced model in the Hankel norm) for stable systems.

Import: `rom_engine.hankel_norm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class OptimalHankelNormROM(ss, hsv, T, Tinv, r, gap_tol=1e-08, reliability_tol=0.0001, backend='numpy', device='cpu')`** ★ — An order-r reduced model achieving `||G - G_r||_Hankel = sigma_(r+1)` exactly (the Adamjan-Arov-Krein/Glover optimum): see module docstring for the full construction, the SISO restriction, and the numerical self-check this class always runs. Most callers should use from_MCK() rather than this constructor.
  - `OptimalHankelNormROM.from_MCK(M, K, B, Cout, C=None, r=10, gap_tol=1e-08, reliability_tol=0.0001, backend='numpy', device='cpu')` — Build an OptimalHankelNormROM directly from second-order mass/stiffness (and, optionally, damping) matrices plus a SINGLE input map B and a SINGLE output map Cout (SISO only: see module docstring): same signature convention as BalancedTruncationROM.from_MCK.
  - `.transfer_function(s)` — H_r(s) = Cout_r (s\*I - A_r)^-1 B_r + D_r.
  - `.frequency_response(omega_array)` — H_r(i\*omega) swept over omega_array: same convention as BalancedTruncationROM.frequency_response(), always squeezed to a 1-D complex array (this class is SISO-only).
  - `.hankel_norm_error_bound()` — sigma_(r+1): the AAK-theoretical EXACT Hankel norm of G - G_r (not just a bound: the exact minimum over every possible order-r system, per the AAK theorem). See numerically_reliable / measured_hankel_norm_error for this package's own empirical check of that claim on THIS construction: if numerically_reliable is False, treat this value with real suspicion, not just noted skepticism.
  - `.is_stable()` — True iff every pole of the reduced model has negative real part.

</details>

<a id="mod-loewner-py"></a>

#### 📦 `loewner.py`

Non-intrusive identification of modal parameters from frequency-response data (Loewner pencil). No M, C, K needed.

Import: `rom_engine.loewner`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class LoewnerROM(f, eta, Phi_tilde, omega_alpha, omega_beta)`** ★ — A non-intrusive modal model identified from complex frequency- response samples via the Loewner pencil (see module docstring).
  - `LoewnerROM.fit(omega_alpha, omega_beta, x_alpha, x_beta)` — Build a LoewnerROM from single-DOF complex response samples (Eqs. 21-27), in omega^2: for undamped structures and loss factors.
  - `LoewnerROM.fit_damped(omega_alpha, omega_beta, x_alpha, x_beta, order=None, tol=1e-12)` — The same in i omega with conjugate samples: exact for viscous damping; `order` truncates noise. Adds `poles` and `singular_values`.
  - `.reconstruct_mode_shapes(X_beta_multi, omega_beta=None)` — Eq. (28): Phi = X_beta_multi @ Phi_tilde -- reconstruct multi-DOF mode shapes from response data sampled at MULTIPLE DOFs, but at the SAME omega_beta interpolation frequencies used to fit() this ROM (Eq. 28's actual precondition -- reusing Phi_tilde against response data sampled at different frequencies is a silent misuse this method guards against below rather than assumes the caller got right).

</details>

<a id="mod-screening-py"></a>

#### 📦 `screening.py`

Cross-ROM stability screening for Loewner identification: keep only modes that recur across many random ROMs.

Import: `rom_engine.screening`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class ScreenedMode(f: float, eta: float, s_total: float, occurrence_count: int)`** ★ (extends `NamedTuple`) — One physical mode surviving cross-ROM stability screening.
- 🔧 **`screen_physical_modes(freq_pool, x_pool, fmin, fmax, rng, n_roms=20, n_interp=9, eps_f=0.005, eps_eta=0.1, tau_s=0.95)`** ★ — Eqs. (30)-(32): build `n_roms` LoewnerROMs from random interpolation-frequency subsets of `freq_pool`, then use the cross-ROM stability criterion to separate genuine physical modes from spurious numerical ones.

</details>

<a id="mod-passivity-py"></a>

#### 📦 `passivity.py`

Passivity (positive-realness) diagnostics for a force-in / velocity-out structural port.

Import: `rom_engine.passivity`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`velocity_transfer_function(H_disp, omega_array)`** ★ — H_vel(i\*omega) = i\*omega * H_disp(i\*omega): the mobility/ admittance transfer function for a collocated force-in/ displacement-out SISO port, derived from H_disp WITHOUT any new state-space "velocity output" construction, since velocity is exactly the time-derivative of displacement (multiplication by i\*omega in the frequency domain).
- 🔧 **`passivity_margin(H_vel)`** ★ — Re[H_vel(i\*omega)] at each swept frequency: the standard frequency-domain positive-realness/passivity margin for a one-port (SISO, collocated force-in/velocity-out) system: a transfer function is positive real iff this margin is >= 0 at every real omega (the frequency-domain form of the KYP/positive-real lemma: see module docstring for the time-domain dissipation-inequality version this is equivalent to).
- 🔧 **`is_passive(H_vel, tol=0.0)`** ★ — True iff passivity_margin(H_vel) >= -tol everywhere swept.

</details>

<a id="grp-rom-nonlinear"></a>

### Nonlinear structural models

<a id="mod-intrusive-nonlinear-rom-py"></a>

#### 📦 `intrusive_nonlinear_rom.py`

Reduced model of a nonlinear finite element model that keeps the nonlinear internal force (intrusive projection) with time integration in reduced coordinates. (Some functions use PyTorch, optional.)

Import: `rom_engine.intrusive_nonlinear_rom`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 2 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`impulse_to_reduced_velocity(V, M_r, P_full, tau0)`** ★ — Impulsive loading (after Georgiou 2005, Eqs. 47-48), generalized: an impulsive full-order load of magnitude/pattern `P_full` (a plain (n_dof,) force vector) applied over a short duration `tau0` imparts a full-order momentum change `M @ v0 = P_full * tau0`, i.e. `v0 = M^-1 @ (P_full * tau0)` -- the scalar `v0 = P*tau0/mass` special case for a single-dof lumped-mass system.
- 🧱 **`class IntrusiveNonlinearROM(V, M, C, internal_force_fn, load_fn, tangent_fn=None)`** ★ — Intrusive nonlinear Galerkin ROM with a full (non-diagonal, non-mass-normalized) reduced mass/damping/stiffness system: see module docstring for the full derivation and the reasoning behind keeping this deliberately separate from `nonlinear_dynamics.py`.
  - `.reduced_internal_force(q)` — f_int_r(q) = V^T @ internal_force_fn(V @ q): the FULL (linear + nonlinear) reduced restoring force, evaluated through the real full-order internal-force routine.
  - `.f_nl(q)` — f_nl(q) = f_int_r(q) - K_r @ q -- the pure NONLINEAR part of the reduced restoring force (the FE-consistent equivalent of the Gauss-Legendre integral nonlinearity of Georgiou 2005, Eqs. 29-33), i.e. what remains after subtracting the linear (zero-state-tangent) contribution `K_r` already captures.
  - `.reduced_tangent(q)` — K_T_r(q) = V^T @ tangent_fn(V @ q) @ V: the reduced tangent stiffness at a general (not necessarily zero) reduced state; used only by `integrate_newton_newmark()`.
  - `.reduced_load(t)` — F_ext_r(t) = V^T @ load_fn(t).
  - `.initial_conditions(u0_full=None, v0_full=None)` — Project a full-order initial displacement/velocity into reduced coordinates by mass-weighted projection through `M_r`
  - `.impulse_to_reduced_velocity(P_full, tau0)` — Instance-method convenience wrapper around the module-level `impulse_to_reduced_velocity()`, reusing this instance's own already-factored `M_r` (no redundant re-factorization).
  - `.integrate_rk4(q0, qdot0, dt, n_steps)` — Fixed-step, classical 4-stage RK4 on `z = [q; qdot]`, built on `parameterized_latent_ode.rk4_step()`.
  - `.integrate_solve_ivp(q0, qdot0, t_span, t_eval=None, **kwargs)` — `scipy.integrate.solve_ivp` on the identical `_rhs()` used by `integrate_rk4()`: any `solve_ivp` keyword (`method=`, `rtol=`, `atol=`, ...) is forwarded unchanged.
  - `.integrate_newton_newmark(q0, qdot0, dt, n_steps, beta=0.25, gamma=0.5, tol=1e-09, max_iter=30, max_backtrack=30)` — Implicit Newmark-beta time integration with a genuine Newton-Raphson corrector every step: for stiff cases where `integrate_rk4()`/`integrate_solve_ivp()` would need an impractically small `dt`. DERIVATION (generalizing `nonlinear_dynamics.
  - `.energy(q, qdot, strain_energy_fn=None)` — Total reduced mechanical energy at one instant: `0.5*qdot^T M_r qdot + U(q)`, where `U(q)` (the reduced strain energy) is supplied by the caller via `strain_energy_fn(q)`: this class has no way to recover a scalar potential from an arbitrary `internal_force_fn` in general (only guaranteed to exist/be single-valued for a genuinely conservative/hyperelastic full-order model), so it is never assumed here, only accepted as an optional argument.
  - `.torch_reduced_matrices(device='cpu', dtype=None)` — Independent torch re-derivation of M_r/D_r/K_r: genuine `V_t.T @ A_t @ V_t` torch matmuls on `self.M`/`self.C`/ `self._K0_full`, NOT `torch.as_tensor(self.M_r)` (which would only be a dtype cast of the already-trusted NumPy result, not an independent cross-check): see module docstring.
  - `.integrate_rk4_torch(q0, qdot0, dt, n_steps, device='cpu', dtype=None, internal_force_fn_torch=None, load_fn_torch=None)` — Torch-native mirror of integrate_rk4(): IDENTICAL step logic, built on the SAME `parameterized_latent_ode.rk4_step()` (reused verbatim, not reimplemented: that function only ever does `+`, `*`, and calls `func`: no NumPy-specific op anywhere in it: so it already works unchanged on torch.Tensor state).
  - `.integrate_newton_newmark_torch(q0, qdot0, dt, n_steps, beta=0.25, gamma=0.5, tol=1e-09, max_iter=30, max_backtrack=30, device='cpu', dtype=None, internal_force_fn_torch=None, ...)` — Torch-native mirror of integrate_newton_newmark(): IDENTICAL a0c..a7c/Keff/G(q)/J(q) algebra (see that method's own docstring for the full derivation, not re-derived here: this is a mechanical port: np.linalg.solve -> torch.linalg.solve, np.max(np.abs(.)) -> torch.max(torch.abs(.)), same Newton-with-backtracking loop, same convergence/backtracking constants and control flow).
- 🧱 **`class MatrixSPDReport(name: str, symmetric: bool, asymmetry: float, eigval_min: float, eigval_max: float, margin: float, positive_definite: bool)`** ★ (extends `NamedTuple`) — Symmetry / positive-definiteness report for one reduced matrix, reusing the eigenvalue-margin style of the reduced-matrix SPD tests (`TestReducedMatricesSPD` in `tests/test_intrusive_nonlinear_rom.py`): symmetry via max absolute asymmetry against a scale-relative tolerance, positive-definiteness via `eigvals.min() / eigvals.max()` on the SYMMETRIC PART (`eigh` requires an exactly symmetric input; using `0.5*(A+A.T)` is the same margin that test computes when `A` is already symmetric to floating-point precision, and degrades gracefully: rather than raising: when it is not, since a damping matrix `D_r` is not guaranteed symmetric in general).
- 🧱 **`class PodRMAnalysis(freq_sorted: np.ndarray, freq_pod_order: np.ndarray, E_hat_sorted: np.ndarray, E_hat_pod_order: np.ndarray, pod_order_index: np.ndarray, diag_E_hat: np.ndarray, uncoupled_freq: np.ndarray, spd_report: dict)`** ★ (extends `NamedTuple`) — Result of `pod_rm_analysis()` -- see that function's docstring for the meaning of every field.
- 🔧 **`pod_rm_analysis(M_r, D_r, K_r, sym_tol=1e-09, pd_margin_tol=1e-08)`** ★ — POD-RM modal diagnostics from a fitted (or plain caller-supplied) reduced mass/damping/stiffness triple `(M_r, D_r, K_r)` -- Georgiou (2005) Eqs. 41-44, 50-60.

</details>

<a id="mod-nonlinear-rom-py"></a>

#### 📦 `nonlinear_rom.py`

Surrogate nonlinear structural ROMs: RBF surrogate of the nonlinear force (MFS-NLROM) and polynomial (ICE / Nash-form) models with their static and dynamic solvers. (Some functions use PyTorch, optional.)

Import: `rom_engine.nonlinear_rom`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 8 classes &nbsp;·&nbsp; 🔧 5 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🧱 **`class ReducedForceModel()`** ★ — Protocol every nonlinear-force model in this family implements.
  - `.fit(q_samples, F_samples, **kwargs)` — Train the model from paired reduced-displacement / reduced nonlinear-force samples.
  - `.predict(q)` — Reduced displacement(s) -> predicted nonlinear force(s).
  - `.jacobian(q)` — dF_nl/dq at a single point q, shape (r, r).
- 🧱 **`class MultiFidelitySurrogate(kernel='multiquadric', sigma=None, ridge=1e-10)`** ★ (extends `ReducedForceModel`) — RBF interpolant of the nonlinear modal force as a function of the LINEAR modal displacement `q_l` -- ported from the validated `mfs-nlrom-beam` skill's `RBFSurrogate`.
  - `.fit(q_l_samples, F_nl_samples)` — q_l_samples : (N, r) linear modal displacement training points.
  - `.predict(q_l)` — q_l : (r,) or (n, r).
  - `.jacobian(q_l)` — dF_nl/dq_l at a single point q_l, shape (r_out, r_in).
  - `.reconstruct_q_nl(q_l, Lambda)` — Eq. 11 (rearranged): q_nl = q_l - F_nl(q_l)/Lambda, using the trained surrogate's F_nl prediction: no Newton-Raphson needed, the defining efficiency property of this method.
- 🧱 **`class NeuralSurrogate(n_modes, hidden_sizes=(32, 32), activation='tanh', lr=0.001, n_epochs=2000, weight_decay=0.0, seed=None, device='cpu')`** ★ (extends `ReducedForceModel`) — MLP surrogate of the nonlinear modal force as a function of the LINEAR modal displacement `q_l`: same protocol and role as `MultiFidelitySurrogate` (Section 3 above), swapping the RBF interpolant for a small feedforward `torch.nn` network.
  - `.fit(q_l_samples, F_nl_samples, n_epochs=None, verbose=False)` — q_l_samples, F_nl_samples : (N, n_modes) -- identical contract to `MultiFidelitySurrogate.fit()`.
  - `.predict(q_l)` — q_l : (r,) or (n, r).
  - `.jacobian(q_l)` — dF_nl/dq_l at a single point q_l, shape (r_out, r_in): same contract as `MultiFidelitySurrogate.jacobian()`, computed via `torch.autograd.grad` (one exact reverse-mode pass per output row) instead of an analytic kernel-derivative formula: the same row-by-row `torch.autograd.grad` technique this project's `fea_engine.autograd_tangent` module already uses for element tangent stiffnesses, applied here to a ROM force surrogate instead of an FE internal-force function.
- 🧱 **`class PolynomialModalROM(n_modes)`** ★ (extends `ReducedForceModel`) — theta_r(q) = sum_{i<=j} B_r(i,j) q_i q_j + sum_{i<=j<=k} A_r(i,j,k) q_i q_j q_k (Nash-form, Eq. 45), fit by ordinary least squares per retained mode -- ported from the validated `mfs-nlrom-beam` skill's `IceRom`.
  - `.fit(q_nl_samples, F_nl_samples)` — q_nl_samples : (N, n_modes) NONLINEAR modal displacement training points (the actual projected full-order solution, not the linear estimate).
  - `.force(q)` — theta(q): direct polynomial evaluation, no Newton-Raphson.
  - `.jacobian(q)` — d(theta_out)/d(q_in) at a single point q, shape (n_modes, n_modes).
  - `.predict(q=None, F_ext=None, Lambda=None, q0=None, tol=1e-10, max_iter=50)` — Either evaluate theta(q) directly (q given, no Newton- Raphson: just the polynomial force at that displacement), or solve Lambda@q + theta(q) = F_ext for q via Newton-Raphson (F_ext AND Lambda given): the second form is what static/ dynamic analysis actually needs, and is the accuracy-for-speed trade-off this whole model family makes relative to `MultiFidelitySurrogate`.
- 🧱 **`class TrainingStrategy()`** ★ — Pluggable training-DATA generation, not pluggable regression.
  - `.generate(*args, **kwargs)`
- 🧱 **`class AppliedLoadStrategy(target_fracs, reference_scale, n_samples, rng)`** ★ (extends `TrainingStrategy`) — Eq. 46-47 / the ICE / Shi & Mei training-load convention: build a per-mode force-scale matrix via `sampling.modal_force_samples()` (OLHS-sampled per-mode target displacement fractions), assemble each training sample's full free-DOF force vector as `F = M_ff @ (V @ f_hat_row)` (so that `V.T @ F == f_hat_row` exactly, for mass-normalized modes: `V.T @ M_ff @ V == I`), solve the FULL nonlinear FOM at each `F`, and project the resulting displacement back onto the basis.
  - `.generate(V, M_ff, basis_freqs_hz, mode_shape_peaks, fom_solver, return_snapshots=False)` — Build training samples by solving the full model at applied loads and projecting the displacements onto `V`. `V` holds the mass-normalized modes.
- 🧱 **`class EnforcedDisplacementStrategy(q_range, n_samples, rng)`** ★ (extends `TrainingStrategy`) — STEP's own convention: prescribe q directly (a displacement PATTERN in the shape of one or a combination of retained modes), solve the full-order model in DISPLACEMENT CONTROL, read back the reaction force.
  - `.generate(V, M_ff, basis_freqs_hz, fom_solver)` — Build training samples by prescribing modal displacements, solving the full model in displacement control, and reading the reaction.
- 🧱 **`class TrajectoryPilotedStrategy(n_target, rng)`** ★ (extends `TrainingStrategy`) — training-data generation piloted by states a dynamic simulation actually VISITS, rather than by independently-sampled per-mode static targets.
  - `.generate(V, basis_freqs_hz, trajectories, fom_solver)` — Build training samples from states visited by the supplied trajectories, projected onto `V`.
- 🔧 **`ICEROM(n_modes)`** ★ — Implicit Condensation and Expansion (Hollkamp & Gordon 2008): `PolynomialModalROM` fit with `AppliedLoadStrategy`-generated training data (the applied-load convention).
- 🔧 **`ShiMeiROM(n_modes)`** ★ — Same regression as `ICEROM`: kept as a separate, honestly- labeled name because the literature (Section 1's citations) distinguishes ICE and Shi & Mei by training-data convention details (e.g. membrane augmentation) this module does not yet implement as a separate option; both currently map to the same `PolynomialModalROM` class.
- 🔧 **`EnforcedDisplacementROM(n_modes)`** ★ — STEP's own convention (Muravyov & Rizzi 2003): `PolynomialModalROM` fit with `EnforcedDisplacementStrategy`-generated training data (no load-scaling formula needed).

- 🔧 **`enhanced_enforced_displacement_rom(V, tangent_fn, amplitudes, max_distinct=2, K_r=None, mode_scales=None)`** ★ — Identify a `PolynomialModalROM` from reduced TANGENT stiffness probes instead of force probes (Perez, Wang and Mignolet 2014; Tiso, Karamooz Mahdiabadi and Marconi 2021, Section 4.5.5.2).
- 🔧 **`EnhancedEnforcedDisplacementROM(V, tangent_fn, amplitudes, max_distinct=2, mode_scales=None)`** ★ — Name matching `ICEROM` / `EnforcedDisplacementROM`: a fitted `PolynomialModalROM` from tangent probes.

</details>

<a id="mod-nnm-py"></a>

#### 📦 `nnm.py`

Nonlinear normal mode backbone curves by multi-harmonic-balance continuation (frequency versus amplitude).

Import: `rom_engine.nnm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🧱 **`class HarmonicBalanceSystem(Lambda, C_r=None, n_harmonics=5, n_time_samples=None)`** ★ — Assembles the LINEAR (+ damping) harmonic-balance operator `A(omega)` for a given modal stiffness `Lambda`, modal damping `C_r`, and number of retained harmonics: pure linear-algebra bookkeeping, no nonlinear force involved yet (that lives in `solve_nnm_backbone`'s own AFT evaluation, since it needs a `ReducedForceModel` this class deliberately does not depend on).
  - `.reconstruct(Z)` — Z, shape (n_coeffs, n) -> q(theta_i), shape (n_time_samples, n).
  - `.project(q_time)` — q(theta_i), shape (n_time_samples, n) -> Z, shape (n_coeffs, n) (exact trigonometric-interpolation coefficients, truncated to n_harmonics: the AFT "inverse" step).
  - `.apply_A(Z, omega)` — Z, shape (n_coeffs, n) -> A(omega) @ Z, same shape.
  - `.apply_dA_domega(Z, omega)` — d(A(omega) @ Z)/domega, same shape as Z.
  - `.linear_matrix(omega)` — Dense (n_coeffs\*n, n_coeffs\*n) matrix form of apply_A(), for Newton-Jacobian assembly.
  - `.dA_domega_matrix(omega)` — Dense (n_coeffs\*n, n_coeffs\*n) matrix form of apply_dA_domega().
- 🔧 **`solve_nnm_backbone(hb, force_model, q_amplitude_range, n_points=20, domain='q_nl', master_mode=0, omega0=None, jacobian='auto', tol=1e-08, max_iter=30)`** ★ — Traces an NNM backbone (frequency vs. amplitude) for the master mode `master_mode`, over `n_points` amplitudes linearly spaced across `q_amplitude_range = (a_min, a_max)`.
- 🔧 **`solve_nnm_backbone_arclength(hb, force_model, a0, n_points=40, direction=1.0, ds=None, domain='q_nl', master_mode=0, omega0=None, jacobian='auto', tol=1e-08, max_iter=30, ...)`** ★ — Traces the SAME kind of NNM backbone as `solve_nnm_backbone` (frequency vs. master-mode amplitude, undamped-autonomous convention: see module docstring), but via genuine PSEUDO- ARCLENGTH continuation (Keller, "Numerical solution of bifurcation and nonlinear eigenvalue problems", 1977) in the combined `[Z_free, a1[master], omega]` space, rather than `solve_nnm_backbone`'s natural-parameter (prescribed-amplitude) continuation.

</details>

<a id="mod-subspace-nnm-py"></a>

#### 📦 `subspace_nnm.py`

NNM backbone of a reduced model in an augmented subspace: diagonalises the basis, identifies the cubic force by enhanced enforced displacement, and calls the harmonic-balance continuation.

Import: `rom_engine.subspace_nnm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`diagonalize_basis(V, K, M)`** ★ — Rotate basis V so that V^T M V = I and V^T K V = diag(omega^2).
- 🔧 **`nnm_backbone_in_subspace(V, K, M, tangent_fn, eed_amplitudes, q_amplitude_range, n_points=6, n_harmonics=3, master_mode=0, max_distinct=2)`** ★ — Backbone of the reduced model on span(V).

</details>

<a id="mod-modal-derivatives-py"></a>

#### 📦 `modal_derivatives.py`

Static and dynamic modal derivatives from a tangent-stiffness callable, maximum-modal-interaction selection, and basis augmentation: the system-driven way to add membrane freedom to a bending basis.

Import: `rom_engine.modal_derivatives`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`directional_stiffness_derivative(tangent_fn, direction, u0=None, step=None, length_scale=1.0, rel_step=1e-06)`** ★ — dK/dq along `direction`: [K_T(u0 + eps d) - K_T(u0 - eps d)] / (2 eps), a central difference.
- 🧱 **`class ModalDerivatives(theta: np.ndarray, directions: np.ndarray, asymmetry: float, n_tangent_evals: int, kind: str)`** ★ — Result of `static_modal_derivatives` / `dynamic_modal_derivatives`.
  - 🏷️ `.n_modes` *(property)\*
- 🔧 **`static_modal_derivatives(K, directions, tangent_fn=None, dK=None, u0=None, step=None, length_scale=1.0, rel_step=1e-06, symmetrize=True)`** ★ — Static modal derivatives theta_ij = -K^-1 (dK/dq_j) phi_i for every pair of `directions`.
- 🔧 **`dynamic_modal_derivatives(K, M, omega2, modes, tangent_fn=None, dK=None, u0=None, step=None, length_scale=1.0, rel_step=1e-06)`** ★ — Dynamic modal derivatives from the bordered system
- 🔧 **`modal_coordinates(Phi, M, u_history)`** ★ — q(t) = Phi^T M u(t) for a displacement history of shape (n_steps, n); returns (n_steps, m).
- 🔧 **`modal_interaction_weights(q_history, dt=1.0)`** ★ — w_ij = integral of |q_i(t) q_j(t)| dt (trapezoid rule) from a cheap LINEAR modal run under the load of interest.
- 🔧 **`select_modal_derivatives(weights, n_select=None, fraction=None)`** ★ — Rank the m(m+1)/2 derivatives (i <= j) by `weights` and return the chosen pairs, highest weight first.
- 🔧 **`augment_with_derivatives(modes, theta, pairs=None, M=None, tol=1e-08, max_vectors=None)`** ★ — Augmented basis [Phi, Psi]: the chosen derivative vectors, made orthogonal to the modes and compressed.

</details>

<a id="mod-mode-correction-py"></a>

#### 📦 `mode_correction.py`

Mode-acceleration and modal-truncation augmentation: cheap closed-form corrections that fix the static contribution lost by truncating modes.

Import: `rom_engine.mode_correction`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`mode_acceleration_correction(K, basis, F)`** ★ — The static correction term
- 🔧 **`mode_acceleration_response(basis, eta, q_cor)`** ★ — x_MA = V @ eta + q_cor -- the mode-acceleration-corrected response (eq.
- 🔧 **`augmented_basis(basis, q_cor, M=None, tol=1e-10)`** ★ — Psi = [V, q_cor_orthogonalized] -- fold the static correction INTO the basis (eq.

</details>

<a id="mod-quadratic-manifold-py"></a>

#### 📦 `quadratic_manifold.py`

Quadratic manifold u = Phi q + 1/2 Omega(q,q): fit from snapshots or built from modal derivatives, configuration-dependent reduced mass and convective force, ECSW on the manifold with simulation-free training, and a reduced static/dynamic model.

Import: `rom_engine.quadratic_manifold`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🧱 **`class QuadraticManifold(Phi, Omega, M=None)`** ★ — u = Phi q + 1/2 Omega(q, q); Omega is (n, m, m) and symmetrised on construction.
  - `.map(q)`
  - `.tangent(q)` — P(q) = Phi + Omega q, shape (n, m).
  - `.second_derivative(qd)` — Omega(q', q') (n,), the convective acceleration of the lifted state.
  - `.reduced_mass(q)`
  - `.convective_force(q, qd)`
  - `.project(u)` — Linear coordinates of a state, q = Phi^T M u (Euclidean if M is None) -- the coordinate the manifold was built around, not a nearest-point projection onto the manifold.
  - `.lift(Q)` — Map columns of Q (m, k) to states (n, k).
- 🔧 **`fit_quadratic_manifold(Phi, snapshots, M=None, ridge=1e-08)`** ★ — Least-squares Omega from snapshots (n, k): minimise sum_k || (u_k - Phi q_k) - 1/2 Omega(q_k, q_k) ||^2, with q_k = Phi^T M u_k (M-orthonormal Phi) and a ridge penalty `ridge` * scale on the coefficients.
- 🔧 **`manifold_from_derivatives(Phi, theta, M=None)`** ★ — Omega = modal derivatives (Jain et al.
- 🔧 **`lifted_training_states(manifold, amplitudes, n_samples=60, seed=0)`** ★ — SIMULATION-FREE training set: modal coordinates drawn uniformly in the box |q_i| <= amplitudes_i (plus the box corners along each axis, so the extremes are covered), lifted through the manifold.
- 🧱 **`class ManifoldECSW(manifold, elem_dofs, elem_force_fn, weights, info=None)`** ★ — ECSW weights on a quadratic manifold, trained on lifted coordinates (no full-order simulation).
  - `.fit(manifold, Q, elem_dofs, elem_force_fn, tol=0.0001, max_elements=None)`
  - 🏷️ `.n_selected` *(property)\*
  - `.reduced_force(q)`
- 🧱 **`class QuadraticManifoldROM(manifold, f_int=None, hyper=None)`** ★ — Reduced model on a quadratic manifold.
  - `.reduced_force(q)`
  - `.static_solve(f_ext, q0=None, tol=1e-12)` — Solve P(q)^T (f_int(Gamma(q)) - f_ext) = 0 for q.
  - `.simulate(f_ext_fn, q0, qd0, dt, n_steps, damping=None)` — Explicit RK4 for M~(q) q'' = P^T f_ext(t) - P^T M Omega(q',q') - reduced_force(q) - C q'.

</details>

<a id="mod-nonlinear-dynamics-py"></a>

#### 📦 `nonlinear_dynamics.py`

Generic reduced nonlinear time integration utilities.

Import: `rom_engine.nonlinear_dynamics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🔧 **`integrate_newmark_surrogate(Lambda, C_r, force_model, F_ext, q0, qdot0, dt, n_steps, domain='q_l', beta=0.25, gamma=0.5, correction='fixed_point', n_fixed_point=4, ...)`** ★ — Reduced nonlinear Newmark-beta time integration, decoupled from any one `ReducedForceModel` implementation.

</details>

<a id="mod-membrane-condensation-py"></a>

#### 📦 `membrane_condensation.py`

Exact full-order static condensation of the in-plane DOFs of a thin structure against a reduced transverse basis (one linear solve per state for von Kármán / Marguerre models).

Import: `rom_engine.membrane_condensation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class ExactMembraneCondensation(K, M, f_int, inplane, basis, keep_tol=1e-3, max_iter=1, tol=1e-10)`** ★ — `basis` (full free-DOF or transverse vectors) is M_tt-orthonormalised in order into `T`; attributes `T`, `kept`, `Z = K_aa^-1 K_at T`, `K_red` (Schur complement), `M_inplane = Z^T M_aa Z`, `M_red = T^T M_tt T + M_inplane`, `n_inplane_solves`.
  - `.field(eta)` — Free-DOF field `(a*(eta), T eta)` with `a* = -K_aa^-1 f_a(0, T eta)` (exact for an in-plane force affine in the in-plane DOFs; `max_iter > 1` iterates otherwise).
  - `.linear_field(eta)` — Linearly slaved field `(-Z eta, T eta)`.
  - `.force(eta)` — Exactly condensed reduced force `T^T f_t(a*(eta), T eta)` (linear part included).
  - `.project(u)` — Reduced coordinates `T^T M_tt u_t` of a free-DOF state.
  - `.frequencies_hz(inertia=True)` — Linear natural frequencies of the condensed model, with or without the in-plane inertia term.
  - `.size` *(property)* — Number of reduced coordinates.

</details>

<a id="mod-membrane-expansion-py"></a>

#### 📦 `membrane_expansion.py`

Membrane-basis estimation and expansion step for nonlinear structural ROMs of thin structures (Hollkamp-Gordon).

Import: `rom_engine.membrane_expansion`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🔧 **`full_displacement(V, q, membrane=None, remainder=None, load=1.0)`**, **`static_remainder(u_static, V, Lambda, f_hat)`** ★ — Complete displacement of a fitted modal model: modes, stretching, static part of the modes left out.
- 🧱 **`class MembraneBasis()`** ★ — Eq. 13-16: estimates a membrane basis `T_m` from the SAME static training data already generated for a bending-only ICE-ROM fit (`AppliedLoadStrategy.generate(..., return_snapshots=True)`), then expands a modal bending-amplitude time history into the physical membrane displacement time history the bending-only prediction structurally cannot produce.
  - `.fit(V, q_nl, W)` — Eq. 15: `T_m ~= [W - Phi_b @ P] @ Q^+`, generalized to any `n_modes` via `_monomial_indices(n_modes, 2)` for Eq. 16's own quadratic-combination design matrix `Q`.
  - `.expand(p_hist)` — Eq. 16 + Eq. 11's expansion term: given a time (or sample) history of modal bending amplitudes, returns the physical membrane displacement history `T_m.T @ q(t)`.

</details>

<a id="mod-output-mode-selection-py"></a>

#### 📦 `output_mode_selection.py`

Output-oriented selection of vibration modes from static and linear information: ranking by a library's contribution to a prescribed output, and a library-only missed-signal stopping measure.

Import: `rom_engine.output_mode_selection`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`linear_output_gradient(output_fn, n, dofs=None, batched=False)`** — Exact gradient at 0 of a linear-plus-quadratic output by central differences on unit vectors (the quadratic part cancels).
- 🔧 **`output_contributions(phi, M, g, shapes)`** — `A_il = (g . phi_i)(phi_i^T M u_l)` for mass-normalised modes and a library of shapes.
- 🔧 **`rank_modes(A, n_base)`** — Modes `n_base, n_base+1, ...` ordered by decreasing `sqrt(sum_l A_il^2)`.
- 🔧 **`missed_signal(A, keep, floor=0.1)`** — Per shape, the long-window RMS of the output signal carried by the omitted modes relative to the full signal, in percent (denominator floored at `floor` x the library median).
- 🔧 **`select_mode_count(A_rank, n_base, threshold, statistic="median", block=4, A_metric=None, floor=0.1)`** ★ — Smallest basis (lowest `n_base` modes plus ranked modes in blocks) whose library `statistic` ("median", "max" or a percentile number) of `missed_signal` is at most `threshold`; returns `(size or None, kept indices or None, table)`. Linear measure: span deficit, not nonlinear coupling.

</details>

<a id="mod-parametric-modes-py"></a>

#### 📦 `parametric_modes.py`

First-order (Nelson-type) sensitivity of eigenvalues and vibration modes to a parameter such as a shape imperfection, plus a first-order mode update.

Import: `rom_engine.parametric_modes`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`mode_sensitivities(K, M, dK, dM=None, n_modes=None, exact=True, modes=None, omega2=None, gap_tol=1e-08)`** ★ — Return (d_omega2, dPhi, info) for the lowest `n_modes` modes.
- 🔧 **`updated_modes(modes, dPhi, step, M=None)`** ★ — First-order updated modes phi + step * dPhi, re-orthonormalised against M (Euclidean if None).

</details>

<a id="mod-exact-step-py"></a>

#### 📦 `exact_step.py`

Closed-form enforced-displacement (STEP) identification of an exactly cubic reduced force: one force evaluation per polynomial term, no least squares.

Import: `rom_engine.exact_step`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`exact_cubic_step(force_fn, K_r, scales)`** ★ — Coefficients of `F_nl = F - K_r q` from `F` at unit enforced displacements in scaled coordinates `q = scales * xi` (singles +-e_i, pairs (+,+), (-,-), (+,-), triples (+,+,+)); returns a `PolynomialModalROM` with `coeffs` set and `n_evaluations` recorded. Exact for an exactly cubic force (von Kármán / Marguerre models, or the force of `ExactMembraneCondensation`).
- 🔧 **`heldout_error(model, force_fn, K_r, scales, n_states=100, seed=101)`** — Largest relative force error over random states `q = scales * xi`, `xi` uniform in [-1, 1].

</details>

<a id="grp-rom-hyper"></a>

### Hyper-reduction, substructures and adaptive reduction

<a id="mod-hyper-reduction-py"></a>

#### 📦 `hyper_reduction.py`

Hyper-reduction for nonlinear ROMs: ECSW (weighted element subset), DEIM/QDEIM and gappy reconstruction, plus a hyper-reduced version of the intrusive nonlinear ROM. Use it so the reduced force no longer needs the full-order model.

Import: `rom_engine.hyper_reduction`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 6 functions</summary>

- **Cost estimate (first estimate only; measured timings decide):** `polynomial_ops(r, degree=3, batch=1, form="unique")`, `hyper_reduced_ops(r, m, batch=1, products=None, pointwise=0.0)`, `panel_cubic_products(r, m)`, `lepage_quadratic_ops(r, m, batch)`, `lepage_crossover(r)`, `crossover_points(polynomial, hyper_fn)`, `time_evaluation(fn, Q)` and `compare_evaluation_cost(poly_ops, hyper_ops, poly_s, hyper_s, tie=0.10)` returning the predicted and measured winner and `agreement` ('agree', 'tie', 'MISMATCH').
- 🔧 **`deim_indices(U)`** ★ — Greedy DEIM point selection for a force basis U (n x m, orthonormal columns preferred).
- 🔧 **`qdeim_indices(U)`** ★ — QDEIM point selection (Drmac & Gugercin 2016): column-pivoted QR of U^T.
- 🧱 **`class DEIM(U, method='deim')`** ★ — Discrete empirical interpolation of a force vector from its values at a few DOFs.
  - `DEIM.from_snapshots(force_snapshots, n_points=None, energy=None, method='deim')` — Build the force basis by SVD of force snapshots (columns), then select points.
  - `.approximate(f_at_indices)` — Approximate the full vector from its values at `self.indices`.
  - `.approximate_reduced(V, f_at_indices)` — V^T f without ever forming the full f: (V^T interp) @ f_P (precompute for speed).
- 🔧 **`gappy_reconstruct(U, indices, f_at_indices)`** ★ — Least-squares gappy-POD reconstruction f ~= U argmin_c \|\| f_P - U_P c \|\| (len(indices) >= m).
- **`cubature_weights(G, b=None, tol=1e-6, *, weights=None, n_modes=None, max_points=None, block_size=None)`** returns a dense weight vector with zeros at discarded points and a diagnostics dictionary. Columns contain unweighted integrands. The optional target must equal `G @ weights` with unit weights by default.
- **`EmpiricalCubature.fit(V, snapshots, point_dofs, point_force_fn, point_tangent_fn=None, tol=1e-6, max_points=None, *, weights=None, n_modes=None, linear_stiffness=None, block_size=None)`** fits point densities with one DOF map per candidate. `fit_batched` accepts callbacks on arrays of point IDs and local states. `linear_stiffness` is an optional exact reduced matrix. Use `reduced_force(q, chunk=None)`, `reduced_tangent(q, chunk=None)` (1-D `q`, or an `(r, B)` column batch returning `(r, B)` / `(B, r, r)`; the constructor flag `state_batched=True` makes batched callbacks take `(E, ndof, b)` states), `n_selected` and `elements` (selected point indices).
- 🔧 **`ecsw_weights(G, b, tol=1e-6, max_elements=None, *, method="lh", max_iterations=None, w0=None, snapshot_stride=1, block=None)`** ★ — Sparse non-negative weights `w >= 0` with `||G w - b|| <= tol * ||b||` (Lawson-Hanson NNLS with an early stop at the tolerance). `method` is `"lh"` (default), `"greedy"` or `"qr"`. `max_iterations` caps the search; `w0` warm-starts the support for `"lh"` and `"greedy"`; `snapshot_stride` is used with `block`. `info` has `residual`, `n_selected`, `iterations`, `method`, `seconds` and `converged`. A `RuntimeWarning` is given if the tolerance is not reached, unless `max_elements` or `max_iterations` ended the search. `ECSW.fit` and `fit_batched` forward these as keyword options.
- 🔧 **`ecsw_training_matrix(V, snapshots, elem_dofs, elem_force_fn)`** ★ — Build (G, b) for `ecsw_weights`.
- 🔧 **`ecsw_training_matrix_batched(V, snapshots, elem_dofs, elem_forces_fn)`** — Same (G, b) with one batched callback `elem_forces_fn(elements, U_local) -> (E, ndof)` per snapshot.
- 🧱 **`class ECSW(V, elem_dofs, elem_force_fn, weights, elem_tangent_fn=None, info=None)`** ★ — Hyper-reduced reduced internal force from a weighted element subset.
  - `ECSW.fit(V, snapshots, elem_dofs, elem_force_fn, elem_tangent_fn=None, tol=1e-06, max_elements=None)`
  - `ECSW.fit_batched(V, snapshots, elem_dofs, elem_forces_fn, elem_tangents_fn=None, tol=1e-06, max_elements=None)` — fit with batched callbacks; the ECSW then evaluates its selected elements in one call (constructor keywords `elem_forces_fn`, `elem_tangents_fn`).
  - 🏷️ `.n_selected` *(property)\*
  - `.reduced_force(q)`
  - `.reduced_tangent(q)`
- 🔧 **`reduced_force_error(ecsw, full_reduced_force_fn, q_test)`** ★ — Relative error of the hyper-reduced reduced force at held-out reduced states `q_test` (rows).
- 🧱 **`class HyperReducedNonlinearROM(V, M, C, load_fn, K0, ecsw)`** ★ (extends `IntrusiveNonlinearROM`) — `IntrusiveNonlinearROM` whose reduced internal force/tangent come from an ECSW element subset.
  - `.reduced_internal_force(q)`
  - `.reduced_tangent(q)`

</details>

<a id="mod-cubature-py"></a>

#### 📦 `cubature.py`

Empirical cubature: a few integration points with positive weights that reproduce the reduced internal force and integrate the volume exactly.

Import: `rom_engine.cubature`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🔧 **`cubature_weights(G, b=None, tol=1e-06, *, weights=None, n_modes=None, max_points=None, block_size=None)`** ★ — Return physical weights and diagnostics for scalar or stacked vector integrands.
- 🧱 **`class EmpiricalCubature(*args, linear_stiffness=None, **kwargs)`** ★ (extends `ECSW`) — ECSW-compatible projection with one DOF map per point (repeat as needed).
  - `.fit(V, snapshots, point_dofs, point_force_fn, point_tangent_fn=None, tol=1e-06, max_points=None, *, weights=None, ...)` *(classmethod)* — Train the rule from displacement snapshots; the callbacks return the force and tangent of one point.
  - `.fit_batched(V, snapshots, point_dofs, point_forces_fn, point_tangents_fn=None, tol=1e-06, max_points=None, *, weights=None, ...)` *(classmethod)* — Same as `fit`, with callbacks that evaluate many points at once.
  - `.reduced_force(q, chunk=None)` — Reduced internal force at the reduced coordinates `q`.
  - `.reduced_tangent(q, chunk=None)` — Reduced tangent stiffness at `q`.

</details>

<a id="mod-cms-py"></a>

#### 📦 `cms.py`

Component mode synthesis: Guyan static condensation and Craig-Bampton substructure reduction, plus coupling of reduced substructures into one model. Use it for assemblies or when parts are reduced separately and joined at interface DOFs.

Import: `rom_engine.cms`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 5 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🧱 **`class GuyanModel(T: np.ndarray, K: np.ndarray, M: np.ndarray, master: np.ndarray, slave: np.ndarray)`** ★
  - `.expand(u_master)`
- 🔧 **`guyan(K, M, master)`** ★ — Static (Guyan-Irons) condensation onto the `master` DOFs. Dense or scipy sparse matrices.
- 🧱 **`class CraigBamptonModel(T: np.ndarray, K: np.ndarray, M: np.ndarray, interface: np.ndarray, internal: np.ndarray, omega_fixed: np.ndarray, n_interface: int, n_modes: int)`** ★ — Reduced substructure.
  - `.expand(coords)` — Full-order displacement from reduced coordinates.
  - 🏷️ `.freq_fixed_hz` *(property)\*
- 🔧 **`craig_bampton(K, M, interface, n_modes=None)`** ★ — Craig-Bampton reduction of one substructure. Dense or scipy sparse matrices (sparse: give `n_modes`).
- 🧱 **`class CoupledModel(subs, interface_maps)`** ★ — Several reduced substructures (Craig-Bampton, or free-interface with interface coordinates) joined at shared interface DOFs. `.reduce_interface(n_keep=None, shapes=None)` returns a `ReducedCoupledModel` with a few interface shapes.
  - 🏷️ `.n` *(property)\*
  - `.solve_modal(n_modes=6)` — Lowest natural frequencies [Hz] and shapes in reduced coordinates.
  - `.local_coords(k, x)` — Reduced coordinates of substructure k extracted from a global reduced vector x.
  - `.expand(k, x)` — Full-order displacement of substructure k for a global reduced vector x.
- 🔧 **`couple(subs, interface_maps)`** ★ — Join reduced substructures; see `CoupledModel`.

- 🧱 **`class FreeInterfaceModel(T: np.ndarray, K: np.ndarray, M: np.ndarray, method: str, omega_free: np.ndarray, interface: np.ndarray, n_modes: int, coordinates: str = "residual")`** ★ — Free-interface reduction of one substructure.
  - `.expand(coords)`
- 🔧 **`free_interface_cms(K, M, interface, n_modes, method='rubin', coordinates=None)`** ★ — Free-interface component mode synthesis with residual flexibility; `coordinates="interface"` gives models for `couple`. Floating parts, dense or scipy sparse matrices.
- 🔧 **`reduced_frequencies(K, M, n=None)`** ★ — Angular frequencies and shapes of reduced matrices; `M` may be singular.
- 🧱 **`class InterfaceReducedModel(T: np.ndarray, K: np.ndarray, M: np.ndarray, S: np.ndarray, omega_interface: np.ndarray, n_interface_kept: int, n_modes: int)`** ★ — Craig-Bampton model whose interface coordinates were replaced by characteristic constraint modes.
  - `.expand(coords)`
- 🔧 **`reduce_interface(cb, n_keep)`** ★ — Interface reduction by characteristic constraint modes (Castanier, Tan and Pierre 2001): solve the eigenproblem of the constraint-mode block, K_bb x = lambda M_bb x, keep the `n_keep` lowest, and replace the physical interface coordinates by their amplitudes.

</details>

<a id="mod-domain-partition-py"></a>

#### 📦 `domain_partition.py`

Split a model into a nonlinear zone and a linear rest, and condense the linear part onto the interface. Includes an indicator that finds the nonlinear zone.

Import: `rom_engine.domain_partition`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`nonlinearity_indicator(elem_dofs, elem_force_fn, elem_tangent_fn, states)`** ★ — kappa_e (see module docstring) for every element.
- 🔧 **`nonlinearity_indicator_batched(elem_dofs, elem_forces_fn, elem_tangents_fn, states)`** ★ — `nonlinearity_indicator` with batched callbacks.
- 🔧 **`select_nonlinear_elements(kappa, threshold, always=())`** ★ — Indices of elements with kappa > threshold, plus the `always` set (for example elements at contact DOFs).
- 🧱 **`class PartitionedModel(elem_dofs, nonlinear_elements, K_linear, n_dof, fixed_dofs=())`** ★ — Nonlinear zone + condensed linear zone.
  - `.condensed_load(f_full)` — The external load on the nonlinear zone, (n_nl,), with the loads applied to the linear interior condensed onto the interface: f\*_B = f_B - K_BI K_II^-1 f_I.
  - `.residual(u_N, f_int_NL, f_ext_N)` — R_N(u_N) = f_int^NL(u_N) + E_B^T K* E_B u_N - f_ext_N, with `f_int_NL` the nonlinear elements' internal force scattered onto the nonlinear zone's DOFs (an (n_nl,) vector) and `f_ext_N = condensed_load(...)`.
  - `.tangent(Kt_NL)` — Tangent of the partitioned residual.
  - `.expand(u_N, f_full=None)` — Full displacement vector from the nonlinear-zone solution: interior by u_I = K_II^-1 (f_I - K_IB u_B).

</details>

<a id="mod-domain-split-py"></a>

#### 📦 `domain_split.py`

Split the elements of a mesh into a reduced domain and a full-order domain. The reduced domain is advanced with a reduced model (see `explicit_reduced_dynamics`); the full-order domain, which contains the region of interest (a crack path, a contact zone) and the elements with boundary conditions or loads, is advanced exactly.

Import: `rom_engine.domain_split`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class DomainSplit()`** ★ — Result of `split_elements`.
  - 🏷️ `.ratio` *(property)* — Fraction of the elements that are in the reduced domain.
- 🔧 **`split_elements(elem_dofs, *, reduced=None, score=None, target_ratio=None, keep_full_dofs=None, keep_full_elements=None)`** ★ — Split elements into reduced and full-order domains.

</details>

<a id="mod-interface-reduction-py"></a>

#### 📦 `interface_reduction.py`

Component mode synthesis for structures with joints: dual Craig-Bampton assembly, joint interface modes and other ways to reduce the interface. Builds on `cms.py`.

Import: `rom_engine.interface_reduction`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 12 functions</summary>

- 🧱 **`class DualCraigBamptonModel(T: np.ndarray, K: np.ndarray, M: np.ndarray, omega_free: np.ndarray, interface: np.ndarray, n_modes: int)`** ★ — T (n, n_modes + n_interface_force_modes), reduced K and M, free-interface frequencies and the interface DOFs.
  - `.expand(coords)` — Full displacements from the reduced coordinates.
- 🔧 **`dual_craig_bampton(K, M, interface, n_modes)`** ★ — Dual Craig-Bampton reduction.
- 🔧 **`couple_dual(models, pairs)`** ★ — Couple dual Craig-Bampton substructures by displacement compatibility.
- 🔧 **`joint_interface_modes(cb, joint, n_modes)`** ★ — Joint interface modes of a Craig-Bampton model `cb`.
- 🧱 **`class InterfaceReducedBasis(T: np.ndarray, K: np.ndarray, M: np.ndarray, S: np.ndarray, interface_modes: np.ndarray, n_modes: int)`** ★ — T (n, n_kept + n_modes), reduced K and M, the coordinate transformation S from the Craig-Bampton coordinates, and the interface modes used.
  - `.expand(coords)` — Full displacements from the reduced coordinates.
- 🔧 **`jim_craig_bampton(K, M, interface, joint, n_modes, n_joint_modes)`** ★ — Craig-Bampton reduction with joint interface modes: fixed-interface modes (`n_modes`), physical non-joint interface DOFs, and `n_joint_modes` joint interface modes replacing the `joint` DOFs (positions within `interface`).
- 🔧 **`gram_schmidt_interface_modes(mode_sets, interface, tol=1e-08, weights=None, n_keep=None)`** ★ — Interface modes from several mode sets by Gram-Schmidt on their interface rows.
- 🔧 **`interface_reduced_craig_bampton(K, M, interface, n_modes, interface_modes)`** ★ — Craig-Bampton model whose interface coordinates are the amplitudes of `interface_modes` (n_interface, k).
- 🔧 **`fourier_interface_basis(angles, n_harmonics)`** ★ — Cos/sin basis (n_nodes, 2H+1) of one scalar field on a ring: [1, cos t, sin t, ..., cos Ht, sin Ht], columns scaled to unit Euclidean norm for uniformly spaced angles.
- 🔧 **`multistage_fourier_basis(ring_index, angles, n_harmonics, snapshots=None, n_ring_modes=None, tol=1e-10)`** ★ — Multi-stage Fourier reduction of a scalar field on a set of rings.
- 🔧 **`trial_vector_derivative_basis(K, modes, tangent_fn=None, dK=None, M=None, tol=1e-08, max_vectors=None, u0=None)`** ★ — Trial vector derivatives of a mode basis: static modal derivatives (`modal_derivatives`) of `modes`, orthogonalised against them and filtered by the Gram eigenvalue cut-off.
- 🔧 **`natural_frequency_errors(K, M, T, n=None)`** ★ — Relative error of the lowest `n` natural frequencies of the model reduced by the basis T (n_dof, r) against the unreduced pair (K, M).
- 🔧 **`mac_matrix(A, B)`** ★ — Modal assurance criterion between the columns of A and B.
- 🔧 **`mac_diagonal(K, M, T, n=None)`** ★ — MAC between the lowest full-order modes and the reduced modes expanded back by T (diagonal entries).

</details>

<a id="mod-component-pod-py"></a>

#### 📦 `component_pod.py`

POD per component for assemblies of non-matching parts joined by a mortar operator. A component basis does not depend on its neighbour, so it can be reused in other assemblies.

Import: `rom_engine.component_pod`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`legendre_interface_parametrisation(s, degree, dofs_per_node=1)`** ★ — Smooth interface displacement fields.
- 🔧 **`component_snapshots(solve_fn, n_params, n_samples, scale=1.0, rng=None, include_extremes=True)`** ★ — Snapshots of one component from `solve_fn(p) -> u` over an optimal Latin hypercube of parameters p in [-scale, scale]^n_params (interface-data coefficients, plus load factors if the caller appends them).
- 🧱 **`class ComponentBasis(snapshots, interface, rank=None, tol=1e-08, unreduced_interface=False)`** ★ — POD basis of one component.
  - `.size` *(property)* — Number of reduced unknowns, including an unreduced interface.
- 🧱 **`class ReducedAssemblyResult(x, u, residual_norm, iterations, converged, n_reduced, n_full)`** ★ — Reduced solution `x`, full displacements `u` and solver information.
- 🧱 **`class ReducedAssembly(basis_a, basis_b, P, interface_a=None, interface_b=None)`** ★ — Master component `a` (reduced POD basis), slave component `b` (interior POD basis, interface eliminated through the mortar operator P of shape (n_slave_interface, n_master_interface)).
  - `.expand(x)` — Full displacements from the reduced unknowns.
  - `.solve(residual, tangent, x0=None, tol=1e-09, max_iter=30)` — Newton on T^T R(T x) = 0. residual(u) -> R (n_full,) = internal force - external force; tangent(u) -> K_t (n_full, n_full), dense or sparse.

</details>

<a id="mod-dual-modes-py"></a>

#### 📦 `dual_modes.py`

Dual modes: non-intrusive membrane enrichment of a vibration-mode basis from static solves of the full nonlinear model (no stiffness derivatives needed).

Import: `rom_engine.dual_modes`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`amplitude_to_load_factor(mode, amplitude)`** ★ — alpha such that the linear response alpha * mode has peak absolute value `amplitude`.
- 🔧 **`dual_modes(K, M, modes, fom_solver, amplitudes, p=None, dominant=None, n_dual=None, n_keep_per_set=None, tol=1e-10)`** ★ — Compute dual modes and return the augmented basis [modes, duals].

</details>

<a id="mod-rubin-dual-basis-py"></a>

#### 📦 `rubin_dual_basis.py`

Free-interface (Rubin) basis enriched with dual modes for structures with a contact patch, and re-identification of the reduced polynomial force from a time history.

Import: `rom_engine.rubin_dual_basis`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`select_by_representation_error(candidates, snapshots, base, M, n_select)`** ★ — Greedy forward selection of columns of `candidates` that most reduce the M-norm representation error of `snapshots` (n, s) in span([base, selected]).
- 🔧 **`rubin_dual_basis(K, M, contact_dofs, n_modes, fom_solver, amplitudes, p=None, dominant=None, n_dual=None, ...)`** ★ — Rubin basis plus dual modes.
- 🔧 **`physical_contact_basis(T, contact_dofs)`** ★ — Basis spanning the same subspace as T whose first len(contact_dofs) columns equal the identity on the contact DOFs (contact DOFs are physical coordinates), followed by columns that vanish on the contact DOFs.
- 🧱 **`class PolynomialForceFit(monomials, coeff, r)`** ★ — g(q) = sum over monomials (index tuples) coeff[m, :] * prod q[idx]; force(q) for a single state (r,) or a history (nt, r); jacobian(q) for a single state.
  - `.force(q)` — Fitted polynomial force at `q` (one state or many).
  - `.jacobian(q)` — Its derivative at one state `q`.
- 🔧 **`reidentify_polynomial_force(M_r, C_r, K_r, q, qd, qdd, f_ext, orders=(2, 3), ridge=0.0)`** ★ — Fit quadratic/cubic reduced force coefficients from a reduced time history.

</details>

<a id="mod-adaptive-rom-py"></a>

#### 📦 `adaptive_rom.py`

Training-free adaptive POD-ECSW controller for time-stepping problems. No offline stage: the controller runs full-order increments, collects snapshots, builds a POD basis and ECSW weights from them, switches to reduced steps, and refreshes the model when a policy says so.

Import: `rom_engine.adaptive_rom`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 5 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class RefreshPolicy()`** ★
  - `.should_refresh(step, since_refresh, state)`
- 🧱 **`class FixedInterval(n_upd)`** ★ (extends `RefreshPolicy`) — Refresh every `n_upd` reduced increments.
  - `.should_refresh(step, since_refresh, state)`
- 🧱 **`class IndicatorPolicy(fn, threshold, min_gap=1)`** ★ (extends `RefreshPolicy`) — Refresh when `fn(state) > threshold` (at least `min_gap` reduced increments after the last refresh).
  - `.should_refresh(step, since_refresh, state)`
- 🧱 **`class CallablePolicy(fn)`** ★ (extends `RefreshPolicy`) — Refresh when `fn(step, since_refresh, state)` is true.
  - `.should_refresh(step, since_refresh, state)`
- 🧱 **`class AdaptiveROMController(full_step, snapshot_fn, builder, *, train_steps, snapshot_interval=1, refresh_steps=None, window=None, policy=None, xi=None)`** ★
  - `.run(state, n_steps)` — Advance `state` by `n_steps` increments.
- 🔧 **`pod_ecsw_builder(elem_dofs, elem_force_fn, make_step, *, energy_threshold=0.999, max_modes=None, tol=1e-06, elem_tangent_fn=None, **selection)`** ★ — Builder for `AdaptiveROMController`: POD basis of the snapshots (`PodBasis`, retaining `energy_threshold` of the energy or `max_modes` modes), ECSW weights from the same snapshots (`ECSW.fit`; `tol` and any `selection` options of `ecsw_weights`), then `make_step(V, ecsw, info)` returns the reduced step callable (`info` has `n_modes` and `n_elements`).

</details>

<a id="mod-history-recovery-py"></a>

#### 📦 `history_recovery.py`

Recovery of element history variables left out of a hyper-reduced mesh. Hyper-reduction evaluates only the selected elements, so the history variables (damage, plastic strain, the largest opening reached) of the left-out elements are not advanced.

Import: `rom_engine.history_recovery`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class GappyRecovery(U, indices)`** ★
  - `.recover(values_at_indices)`
  - `.cost(n_steps, recoveries_per_step=1.0)`
- 🧱 **`class CatchUpRecovery(update_fn, left_out, rate)`** ★
  - `.step(k, u, history)` — Call once per increment `k` with the current state `u` and the history vector (modified in place and returned): every `rate`-th increment `history[left_out] = update_fn(left_out, u, history)`.
  - `.cost(n_steps)`
- 🧱 **`class RefreshRecovery(interval)`** ★
  - `.needs_full_step(k)` — True at the increments where the full-order mesh must be evaluated.
  - `.cost(n_steps, n_elements=None, n_selected=None)`
- 🔧 **`recovery_error(recovered, reference)`** ★ — Relative 2-norm error of a recovered history vector against the full-order one.

</details>

<a id="mod-explicit-reduced-dynamics-py"></a>

#### 📦 `explicit_reduced_dynamics.py`

Central-difference time stepping of a subdomain with a reduced acceleration.

Import: `rom_engine.explicit_reduced_dynamics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🧱 **`class ReducedExplicitIntegrator(Phi, M, f_ext, *, f_int=None, f_int_reduced=None, f_ext_reduced=False)`** ★ — Explicit central-difference integrator with reduced acceleration (see module docstring).
  - `.acceleration(x, t)` — Acceleration of the state `x` (u in mode "full", q in mode "reduced") at time t.
  - `.to_reduced(u)` — Mass-orthogonal coordinates q = (Phi^T M Phi)^-1 Phi^T M u of a subdomain vector.
  - `.run(x0, v0, dt, n_steps, t0=0.0)` — Central difference from `x0`, `v0`; returns `(X, info)` with X (n_steps+1, len(x0)) the state history (u or q) and `info = {"seconds", "dt", "n_steps"}`.
- 🔧 **`stable_step(K, M, Phi=None)`** ★ — Central-difference stability limit `2 / omega_max` with omega^2 the largest eigenvalue of M^-1 K, for the full subdomain (`Phi=None`) or the reduced model (K, M projected on `Phi`).
- 🔧 **`step_operations(n, m, element_ops, reduced=True)`** ★ — Multiplications per time step.

</details>

<a id="grp-rom-contact"></a>

### Contact and joints

<a id="mod-complementarity-py"></a>

#### 📦 `complementarity.py`

Small dense linear complementarity solvers and the reduced contact solve. `rom_engine` does not import `fea_engine`, so it carries its own copies. Problem: `w = A z + q >= 0`, `z >= 0`, `z . w = 0`.

Import: `rom_engine.complementarity`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`complementarity_violation(lam, gap)`** ★ — Max violation of gap >= 0, lam >= 0, lam * gap = 0 (0 means all three hold).
- 🔧 **`lcp_lemke(A, q, max_iter=None, tol=1e-12)`** ★ — Lemke's algorithm for w = A z + q, z >= 0, w >= 0, z.w = 0.
- 🔧 **`lcp_active_set(A, q, max_iter=100, tol=1e-12, active0=None)`** ★ — Primal-dual active-set method for the LCP of a symmetric positive definite A (Hintermueller-Ito-Kunisch).
- 🔧 **`solve_lcp(A, q, method='active_set', active0=None)`** ★ — Dispatch: 'active_set' (default, optional warm start `active0`) or 'lemke'.
- 🔧 **`solve_reduced_contact(A_r, b_r, B_r, c_r, method='active_set')`** ★ — Solve the reduced unilateral contact problem A_r u = b_r + B_r^T lam, B_r u >= c_r, lam >= 0, lam . (B_r u - c_r) = 0 with A_r symmetric positive definite (p x p), B_r (m x p), c_r (m,).

</details>

<a id="mod-contact-dual-basis-py"></a>

#### 📦 `contact_dual_basis.py`

Reduced contact with a non-negative basis for the contact forces, so that the reduced model cannot pull on a surface. Static and dynamic.

Import: `rom_engine.contact_dual_basis`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 4 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🧱 **`class NMFBasis(U, V, rel_error, n_iter)`** ★ — U (n x r, columns of unit 2-norm, >= 0), V (r x m, >= 0), rel_error (Frobenius, relative), n_iter.
  - `.rank` *(property)* — Number of basis vectors.
- 🔧 **`nonneg_dual_basis(snapshots, rank, n_iter=500, tol=1e-09, seed=None)`** ★ — NMF X ~ U V of non-negative multiplier snapshots (columns), by hierarchical alternating least squares.
- 🔧 **`svd_dual_basis(snapshots, rank)`** ★ — Leading left singular vectors of the multiplier snapshots (no positivity).
- 🔧 **`active_snapshot_columns(multiplier_snapshots, tol=0.0)`** ★ — Indices of snapshot columns with any multiplier above `tol`: contact-free steps give an all-zero column that adds nothing to the dual basis (Balajewicz et al. 2015, Section 4.4).
- 🧱 **`class ContactROMResult(u, lam, u_r, lam_r, gap, ok)`** ★ — u (full displacements), lam (full multipliers, >= 0 when the dual basis is non-negative), lam_r, u_r, gap (B u - c on the full constraints), ok (LCP solved).
- 🧱 **`class ContactROMDynamicResult(u_r, lam_r, v_r, u, lam, gap, ok, failed_step, message, iterations)`** ★ — Output of `ContactROM.solve_dynamic`. u_r, lam_r, v_r: reduced displacements, multipliers and velocities, (n_steps + 1, p), (n_steps + 1, p_lam), (n_steps + 1, p).
- 🧱 **`class ContactROM(K, B, U, U_lam, method='active_set', M=None)`** ★ — Reduced unilateral contact model with a primal basis U (n x p) and a dual basis U_lam (m x p_lam).
  - `.sizes` *(property)* — `(displacement modes, contact-force modes)`.
  - `.solve(f, c)` — Static reduced contact solve for load `f` and gap offset `c`; returns a `ContactROMResult`.
  - `.solve_dynamic(force, c, dt, n_steps, u0=None, v0=None, scheme='bdf2', warm_start=True, lift=True)` — Reduced contact dynamics M_r u_r'' + A_r u_r = U^T f(t) + B_r^T lam_r, B_r u_r >= c_r, lam_r >= 0, complementarity, stepped with BDF2 (a BDF1 first step; the same scheme as `fea_engine.solve_contact_dynamics(scheme="bdf2")`, written out on the reduced matrices): (9 M_r / (4 dt^2) + A_r) u_{n+1} = f_r + B_r^T lam_r + M_r [3 (4 u_n - u_{n-1}) / (4 dt^2) + (4 v_n - v_{n-1}) / (2 dt)], v_{n+1} = (3 u_{n+1} - 4 u_n + u_{n-1}) / (2 dt).
  - `.inf_sup_report()` — Rank diagnostic of the reduced constraint matrix B_r = U_lam^T B U (Fauque et al. 2018): the saddle-point problem is well posed only if B_r has full row rank, which needs p >= p_lam.
- 🔧 **`sparse_dictionary_fit(dictionary, target, n_atoms, tol=1e-12)`** ★ — Approximate `target` (m,) by a NON-NEGATIVE combination of at most `n_atoms` columns of `dictionary` (m x N): greedy atom selection by correlation with the residual, then non-negative least squares on the selected set.

</details>

<a id="mod-contact-greedy-py"></a>

#### 📦 `contact_greedy.py`

Choose the snapshots of a parametric contact ROM greedily, driven by how much the reduced solution violates the contact conditions (no full-order solve needed for the indicator).

Import: `rom_engine.contact_greedy`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 4 functions</summary>

- 🔧 **`contact_condition_indicator(K, B, f, c, u, weights=(1.0, 0.0, 0.0))`** ★ — Violation of the contact conditions by a (reduced) displacement u, per the formula above.
- 🧱 **`class ContactConditionIndicator(K, B, f, weights=(1.0, 0.0, 0.0), max_dense_bytes=1000000000.0)`** ★ — The contact-condition indicator of `contact_condition_indicator` with the force estimate lam_hat = (B^T)^+ (K u - f) prepared once.
  - `.for_parameter(c_of_p)` — `indicator(p, u)` for `greedy_contact_sampling`: the offset of parameter p is `c_of_p(p)`.
- 🧱 **`class GreedyContactHistory()`** ★ — selected (indices into the candidate list, in order), indicator_max (maximum indicator over the remaining candidates after each round), n_snapshots (parameters sampled), n_columns (snapshot columns collected: n_snapshots for vector snapshots, the total number of time steps for trajectories), converged, stop_reason ("tol", "rel_tol", "exhausted" when no candidate is left, "max_snapshots").
  - `.n_snapshots` *(property)* — Number of selected snapshots.
- 🔧 **`trajectory_indicator(step_indicator)`** ★ — Turn an indicator for one state, `step_indicator(p, u)` with u of shape (n,), into one for a trajectory: for a ROM output of shape (n, T) it returns the sum of the indicator over the T columns (the source's indicator sums over the time steps); a 1-D output is passed through unchanged.
- 🔧 **`linear_basis_schedule(p_first, p_last, n_last)`** ★ — Basis size as a function of the round number n = 1, 2, ...: p(n) = floor(p_first + (n - 1) (p_last - p_first) / (n_last - 1)), growing linearly from p_first at round 1 to p_last at round n_last (and beyond, clipped to p_last).
- 🔧 **`greedy_contact_sampling(candidates, fom_solve, make_rom, indicator, max_snapshots, tol=0.0, first=0, rel_tol=None, pass_round=False)`** ★ — Weak greedy loop.

</details>

<a id="mod-contact-hyper-reduction-py"></a>

#### 📦 `contact_hyper_reduction.py`

Element-weighted hyper-reduction (ECSW) for contact: elements at the contact zone stay exact, every constraint keeps the elements it needs, and contact forces outside the selection are rebuilt.

Import: `rom_engine.contact_hyper_reduction`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`ecsw_weights_with_required(G, b, required, tol=1e-06, max_elements=None)`** ★ — ECSW weights with the elements in `required` pinned at weight one: the remaining columns are fitted to b - G[:, required].sum(1) by the same sparse non-negative least squares as `ecsw_weights`.
- 🔧 **`fit_contact_aware_ecsw(V, snapshots, elem_dofs, elem_force_fn, required_elements, elem_tangent_fn=None, tol=1e-06, max_elements=None)`** ★ — `ECSW.fit` with `required_elements` (for instance every element touching a potential contact DOF) kept at weight one.
- 🔧 **`complete_constraint_elements(selected, constraint_elements)`** ★ — Complete a selected element set so that every constraint it touches can be evaluated.
- 🔧 **`reconstruct_contact_forces(S_lam, inside, lam_inside, gap)`** ★ — Contact forces on ALL constraints from the values on the `inside` ones (Fauque et al. 2018, Eq. 41).
- 🔧 **`rank_deficiency(B, V, rows=None, tol=1e-10)`** ★ — Number of reduced constraints that are linearly dependent: rows - rank(B[rows] V).
- 🔧 **`enrich_basis_for_constraints(V, B, rows=None, tol=1e-10)`** ★ — Append unit vectors at constraint DOFs until B[rows] V' has full row rank (hybrid reduced / full-order basis, Fauque et al. 2018).
- 🧱 **`class ReducedContactNewtonResult(q, u, lam_r, lam, iterations, converged)`** ★ — q (reduced coordinates), u (lifted displacements), lam_r, lam (lifted multipliers when U_lam is given), iterations, converged.
- 🔧 **`solve_reduced_contact_newton(ecsw, f_ext, V, B, c, U_lam=None, q0=None, tol=1e-09, max_iter=60, method='active_set')`** ★ — Unilateral contact with a hyper-reduced nonlinear internal force.

</details>

<a id="mod-contact-rid-py"></a>

#### 📦 `contact_rid.py`

Hybrid hyper-reduction of contact on a reduced integration domain: the equations are written on a small part of the mesh, where the contact forces stay finite-element unknowns. **Sign convention differs** from `contact_solvers`: here `K U + B^T Lam = F`, `B U <= D`.

Import: `rom_engine.contact_rid`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 10 functions</summary>

- 🔧 **`pod_by_information_rate(S, eps_tol)`** ★ — POD basis of the snapshot matrix S (N x Ns) truncated by the information rate (Eq. 18 of Fauque et al.): the smallest l with sum_{j<=l} sigma_j^2 / sum_j sigma_j^2 >= 1 - eps_tol.
- 🔧 **`deim_rid_indices(*bases)`** ★ — Union of the DEIM interpolation indices of several bases (paper Sec. 4.2: apply DEIM to the primal basis AND to the multiplier basis so the RID also contains the important contact zones).
- 🔧 **`rid_elements(elem_dofs, n_dof, dof_indices, layers=0, previous=None)`** ★ — RID = every element in the support of the shape functions of `dof_indices` (paper Eq. 20), plus `layers` rings of neighbouring elements (an element is a neighbour if it shares a DOF with the current set), plus the elements of `previous` (the RID can only grow during a greedy loop).
- 🔧 **`rid_dofs(elem_dofs, n_dof, rid_elems)`** ★ — Split the DOFs for the RID. P : DOFs ALL of whose incident elements lie in the RID.
- 🔧 **`contact_rows_in_rid(B, P)`** ★ — Rows of the potential-contact matrix B whose gap can be evaluated with DOFs of P only (every nonzero column of the row lies in P).
- 🧱 **`class HybridHRResult(u, lam, gamma, ok)`** ★ — u (N,) reconstructed displacement V gamma; lam (len(rows),) multipliers on the RID contacts; gamma; ok.
- 🧱 **`class HybridHRContact(V, B, P, ext, rows, enrich=True)`** ★ — Hybrid hyper-reduced contact model (Eq. 38 of the source).
  - `.n_unknowns` *(property)* — Primal reduced unknowns + RID multipliers (the 'total number of unknowns' of the source's Table 1).
  - `.inf_sup_deficiency()` — 0 when B_r = B[rows] V has full row rank (extended LBB condition of Property 1).
  - `.solve(K_Pext, F_P, D_rows)` — Solve (V_P^T K[P,ext] V_ext) gamma + BV^T Lam = V_P^T F_P , BV gamma <= D_rows, Lam >= 0, complementarity.
- 🔧 **`restricted_fom_solve(K_PP, K_PI, F_P, u_I, B_P, D, B_I=None)`** ★ — Full-order contact problem written ONLY on the RID, with the interface DOFs imposed (paper Sec. 5.4).
- 🔧 **`snapshot_interpolator(params, values)`** ★ — Interpolate snapshot columns in the parameter space: values (n x Ns) at params (Ns x d) -> callable mu -> (n,).
- 🔧 **`h1_norm(x, M_H1)`** ★ — sqrt(x^T M x) with M the H1 Gram (mass + stiffness) matrix of the primal space.
- 🔧 **`dual_h1_norm(x, M_H1)`** ★ — (H1)' norm of a dual vector: sqrt(x^T M^-1 x) (paper Sec. 2, notation: <v,v'>_F = xi^T M_E^-1 xi').
- 🔧 **`interpolation_indicator(u_hr, lam_hr, u_ref, lam_ref, M_H1_P, M_H1_rows)`** ★ — eta = eta_u + eta_lam (paper Eq. 43), the relative discrepancy between the hyper-reduced solution and the FOM solved on the RID with interpolated interface data (u_ref, lam_ref from `restricted_fom_solve`): `eta_u = ||u_hr - u_ref||_H1 / ||u_ref||_H1` on P, `eta_lam = ||lam_hr - lam_ref||_(H1)' / ||lam_ref||_(H1)'` on the RID contacts.

</details>

<a id="mod-contact-validation-py"></a>

#### 📦 `contact_validation.py`

Error measures for reduced contact models, normalised by the largest reference value.

Import: `rom_engine.contact_validation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`max_normalised_error(approx, reference)`** ★ — max \|approx - reference\| / max \|reference\| (0 if both vanish).
- 🧱 **`class ContactErrors(displacement, gap, force, complementarity, active_agreement)`** ★ — displacement, gap, force: max-normalised errors; complementarity: max violation of gap>=0, lam>=0, lam\*gap=0 of the approximation; active_agreement.
  - `.as_dict()` — The errors as a dictionary.
- 🔧 **`contact_set_agreement(lam_a, lam_b, tol=0.0)`** ★ — Jaccard index of {lam_a > tol} and {lam_b > tol}; 1 if both are empty.
- 🔧 **`contact_errors(u, lam, gap, u_ref, lam_ref, gap_ref)`** ★ — Compare a reduced solution (u, lam, gap) to a full-order reference.

</details>

<a id="mod-contact-comparison-py"></a>

#### 📦 `contact_comparison.py`

Run several reduced contact models on the same held-out inputs and tabulate their errors, sizes, times and effective speed-up.

Import: `rom_engine.contact_comparison`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 2 functions</summary>

- 🔧 **`compare_contact_models(fom, variants, test_inputs, n_queries=None, repeats=1)`** ★ — Run `fom` and every variant on `test_inputs`. variants : dict name -> dict(predict=callable, offline_time=0.0, size=None, n_elements=None).
- 🔧 **`format_contact_comparison(table)`** ★ — Plain-text table of `compare_contact_models` output.

</details>

<a id="mod-friction-contact-models-py"></a>

#### 📦 `friction_contact_models.py`

Dry-friction contact elements (Jenkins, stick-slip with lift-off) for harmonic balance.

Import: `rom_engine.friction_contact_models`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class JenkinsContact(n_dof, tangential_dofs, k_t, mu, N0, normal_dofs=None, k_n=0.0)`** ★ — A set of Jenkins macro-slip contact elements acting on an n-DOF reduced (or physical) model.
  - `.force(q_time)` — Friction and normal contact forces at every time sample, shape `(NT, n)`.
  - `.jacobian(q_time)` — Their derivative with respect to the motion over the period.
  - `.tangential_force_and_load(q_time, element=0)` — (f_t, N) time histories of one element, for hysteresis plots and energy checks.
- 🔧 **`jenkins_hysteresis_energy(vt, ft)`** ★ — Energy dissipated per period, the area of the closed (v_t, f_t) loop, by the trapezoid rule over the periodic sample sequence.

</details>

<a id="mod-forced-response-hbm-py"></a>

#### 📦 `forced_response_hbm.py`

Forced, damped steady-state response of a reduced model with local nonlinearities, followed along frequency through folds (harmonic balance with arc-length continuation). For free vibration use `nnm.py`.

Import: `rom_engine.forced_response_hbm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🧱 **`class PolynomialForce(n_dof, terms)`** ★ — f_nl = sum over terms (dof, coefficient, power) of coefficient * q[dof]**power on that DOF (e.g. a cubic spring).
  - `.force(q_time)` — Nonlinear force at every time sample, shape `(NT, n)`.
  - `.jacobian(q_time)` — Derivative of that force with respect to the motion over the whole period.
- 🧱 **`class ForcedHBM(M, C, K, n_harmonics=3, n_time_samples=None)`** ★ — Harmonic-balance operator of M q'' + C q' + K q = F with H harmonics (+ mean) and NT time samples.
  - `.A(w)` — Linear harmonic-balance matrix at frequency `w`.
  - `.dA_dw(w)` — Its derivative with respect to frequency.
  - `.nl_coefficients(z, force_model)` — Harmonic coefficients of the nonlinear force, and the motion in time.
  - `.residual(z, w, F, force_model=None)` — Harmonic-balance residual at coefficients `z` and frequency `w`.
  - `.jacobian_z(z, w, force_model=None)` — Derivative of the residual with respect to `z`.
  - `.harmonic_amplitude(z, dof, k=1)` — Amplitude of harmonic `k` at one degree of freedom.
  - `.forcing(f_cos, f_sin=None, harmonic=1)` — Excitation coefficient array (NC, n): f_cos cos(k w t) + f_sin sin(k w t) at the given harmonic.
- 🧱 **`class ForcedResponse(omega, Z, amplitude, iterations, completed, dof)`** ★ — omega (n_pts,), Z (n_pts, NC, n), amplitude (n_pts,) of the monitored DOF's first harmonic, plus the number of corrector iterations per point and whether the run reached the end of the range.
- 🔧 **`forced_response_continuation(hbm, force_model, F, w_start, w_end, dof=0, ds=None, ds_min=None, ds_max=None, ...)`** ★ — Trace the forced response from w_start to w_end (either order) by pseudo-arclength continuation.
- 🔧 **`equivalent_resonance(omega, amplitude)`** ★ — Equivalent resonance frequency, peak amplitude and half-power damping ratio of one response curve.
- 🔧 **`equivalent_properties_vs_force(hbm, force_model, F_unit, levels, w_start, w_end, dof=0, **kwargs)`** ★ — Equivalent resonance frequency and damping versus response amplitude: run the continuation for each force level (F = level * F_unit) and apply `equivalent_resonance`.

</details>

<a id="mod-hyper-reduced-hbm-py"></a>

#### 📦 `hyper_reduced_hbm.py`

Hyper-reduction of joint elements in harmonic balance, trained without time integration, and an error indicator that needs no full-order solution.

Import: `rom_engine.hyper_reduced_hbm`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🧱 **`class JointElementSet(n_dof, elements)`** ★ — A list of joint elements with global DOFs.
- 🔧 **`harmonic_training_matrix(hbm, joints, W, orbits)`** ★ — (G, b) of the harmonic ECSW training. hbm is the REDUCED `ForcedHBM` (coefficient layout of the orbits); `orbits` an iterable of reduced coefficient arrays Q of shape (NC, r).
- 🔧 **`fit_harmonic_ecsw(hbm, joints, W, orbits, tau=0.01, max_elements=None)`** ★ — Sparse non-negative weights for the joint elements.
- 🧱 **`class HyperReducedJointForce(joints, W, weights=None)`** ★ — Reduced joint force for `ForcedHBM` on the reduced coordinates q (n = r): sum_e xi_e W_e^T f_e(W_e q).
  - `.force(q_time)` — Weighted joint force of the selected elements, in reduced coordinates, at every time sample.
  - `.jacobian(q_time)` — Its derivative with respect to the motion over the period.
- 🔧 **`residual_error_indicator(hbm_full, joints, W, Q, omega, F_full, excitation_dof)`** ★ — Error indicator E of Eq. 50 for a reduced orbit Q (NC, r) at excitation frequency `omega`.

</details>

<a id="mod-operator-inference-py"></a>

#### 📦 `operator_inference.py`

Learn reduced mass and stiffness matrices from data (states, accelerations, forces) without the full matrices, keeping contact degrees of freedom physical, then use them in contact dynamics.

Import: `rom_engine.operator_inference`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 5 functions</summary>

- 🔧 **`static_coupling(solve_interior, n_boundary)`** ★ — Psi from static solves.
- 🔧 **`lstsq_coupling(U_interior, U_boundary, Phi)`** ★ — Psi minimising the part of the interior data not spanned by Phi.
- 🔧 **`craig_bampton_transformation(boundary, n_full, Phi, Psi)`** ★ — T (n_full, n_b + r) with u = T [u_b; q]; `Phi` and `Psi` are given on the interior DOFs (ascending order of the DOFs not in `boundary`).
- 🔧 **`fit_spd_operators(X, A, F, tol=1e-12, max_nfev=200, floor=1e-08)`** ★ — Fit symmetric positive definite (M, K) to M A + K X = F (columns are time samples) in the least-squares sense.
- 🧱 **`class OperatorInferenceModel(M, K, T, boundary, info=None)`** ★ — Reduced operators M, K in the coordinates x = [u_b; q] and the transformation T to the full state.
  - `.expand(x)` — Full displacements from the reduced coordinates.
  - `.reduced_state(U)` — Project full states (n_full, nt) onto the reduced coordinates by least squares.
  - `.simulate_contact(force, B, c, h, n_steps, u0=None, v0=None, method='active_set')` — Contact dynamics in reduced coordinates. force(t) -> full load vector; B (m, n_full) gap map (or (m, n_boundary) acting on the boundary coordinates when its width equals n_boundary); c offsets (B u >= c).
- 🔧 **`infer_contact_operators(U, A, F, boundary, Phi, Psi, omega2=None, **kw)`** ★ — Fit the Craig-Bampton-structured model from full-order data. With `omega2` (squared fixed-boundary frequencies) only the boundary blocks are fitted (`fit_with_known_modes`).

</details>

<a id="grp-rom-homogenization"></a>

### Reduced-order homogenization

<a id="mod-roh-phase-field-py"></a>

#### 📦 `roh_phase_field.py`

Fish reduced-order homogenization with a matrix phase field (Liu & Yuan 2023). How to use it: [User Guide](USER_GUIDE.md#s-roh-pfm). The library does not import `fea_engine`; pass a solved `UnitCell`. All names are also in `rom_engine`.

Import: `rom_engine.roh_phase_field`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class ReducedOrderHomogenization(cell, partition=None, bc='periodic')`** ★ — Offline ROH operators of a periodic unit cell.
- 🧱 **`class ROHPhaseFieldCell(roh, Gc, ell, model='AT2', damage_phases=(0,), k=1e-08, split='none')`** ★ — Damaging periodic cell: matrix partitions follow AT1/AT2, the others stay elastic.
  - `ROHPhaseFieldCell.from_cell(cell, Gc, ell, partition=None, n_matrix=1, matrix=0, seed=0, **opts)` *(classmethod)* — Build the ROH operators from a periodic unit cell and this object.
  - `.copy()` — Independent state, shared offline operators.
  - `.reset()` — Virgin state, operators kept.
  - `.step(strain=None, stress=None)` — Advance to the given macroscopic `strain` (`nan` = stress-driven).
  - `.run(strains, stress=None)` — `step` through a sequence of macroscopic strains.
  - `.element_damage()` — Damage of each element (the value of its partition).
  - `.fields()` — Local element averages from the stored influence functions: `strain`, `stress`, `damage`, macros.
- 🔧 **`split_matrix_partitions(mesh, phase, n_matrix=1, matrix=0, seed=0)`** ★ — Element partition index: `n_matrix` groups of the matrix (k-means on centroids) and one group per other phase.

</details>

<a id="mod-degraded-stiffness-py"></a>

#### 📦 `degraded_stiffness.py`

Homogenized stiffness `C(d)` of a periodic unit cell in which the damaged phases share one damage value. The stiffness of those phases is multiplied by `g(d) = (1-d)^2 (1-k) + k`. The cell is solved at a set of `g` values and interpolated, so `C(d)`, `C'(d)` and `C''(d)` are table lookups. At `d = 1` the table follows the homogenized cell. The library does not import `fea_engine`; `from_cell` uses the same cell operators as `fea_engine.UnitCell`. `DegradedStiffnessTable` is also importable from `rom_engine`.

Import: `rom_engine.degraded_stiffness`.

The table assumes a response that is linear in strain at fixed damage, with no tension-compression split, other phases elastic, and damage uniform over the cell. For the piecewise-constant eigenstrain model, see `roh_phase_field.py`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions</summary>

- 🧱 **`class DegradedStiffnessTable(d, C)`** ★ — `C(d)` on a uniform grid of `d` in [0, 1].
  - `DegradedStiffnessTable.from_cell(cell, damaged_phases=(0,), k=1e-06, n_table=4001, g_nodes=None)` *(classmethod)* — Homogenize `cell` at the `g` values `g_nodes` (default: 42 values, dense near `k`).
  - `.map(func)` — New table with `func` applied to every stiffness (rotation, plane-stress condensation, units).
  - `.__call__(d, derivative=0)` — Linear interpolation of `C`, `C'` or `C''` at `d` (any shape); returns `d.shape + (m, m)`.

</details>

<a id="grp-rom-research"></a>

### Diagnostics and research modules

<a id="mod-dataset-diagnostics-py"></a>

#### 📦 `dataset_diagnostics.py`

Checks on a training set before fitting: parameter-space coverage gaps and related diagnostics.

Import: `rom_engine.dataset_diagnostics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 3 functions</summary>

- 🔧 **`parameter_coverage_report(param_table, n_bins=10, param_names=None)`** ★ — Per-parameter coverage histogram + gap flag for a design-of- experiments parameter table.
- 🔧 **`pca_dimensionality(X, variance_threshold=0.95)`** ★ — SVD-based PCA dimensionality estimate: no scikit-learn dependency (this package already avoids adding one for a single small utility; SVD of the centered data matrix is the exact same computation scikit-learn's own PCA performs internally).
- 🧱 **`class GPSurrogate(length_scale=None, noise=1e-06, signal_var=None)`** ★ — A minimal, hand-rolled Gaussian-Process regressor -- isotropic squared-exponential kernel, median-heuristic length scale by default, small noise/nugget regularization, exact (Cholesky) training.
  - `.fit(X, y)`
  - `.predict(X, return_std=False)`
- 🔧 **`sobol_indices(bounds, model_fn, n_samples=512, rng=None)`** ★ — First-order (Saltelli 2010) and total-order (Jansen 1999) Sobol' sensitivity indices for `model_fn`, a cheap callable (n, d) -> (n,).

</details>

<a id="mod-rom-diagnostics-py"></a>

#### 📦 `rom_diagnostics.py`

Error decomposition of a surrogate-force nonlinear ROM: representability of the basis, Galerkin dynamics with the exact projected force, and force approximation, from two reduced runs with the same integrator.

Import: `rom_engine.rom_diagnostics`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 1 function</summary>

- 🧱 **`class SurrogateForceROM(galerkin_rom, force_model, model_returns="nonlinear", fd_step=1e-6)`** ★ (extends `IntrusiveNonlinearROM`) — Reuses the matrices, load projection and NumPy integrators of an exact-force `IntrusiveNonlinearROM`; only the restoring force differs (`K_r q + F_nl(q)` from `force_model.force` or `.predict`, or the whole force with `model_returns="total"`). Jacobian from `force_model.jacobian`, else central differences. Torch integrators refused.
  - `.reduced_internal_force(q)` — Reduced internal force (linear part plus surrogate).
  - `.f_nl(q)` — Surrogate nonlinear force at the reduced coordinates.
  - `.reduced_tangent(q)` — Its tangent.
- 🧱 **`class ErrorDecomposition`** (dataclass) — `t`, `q_fe`, `q_g`, `q_s`; `relative_rms` and `relative_max` per component (`representability`, `dynamics`, `force`, `total`, `in_span`); `modal_rms` (normalised modal error per coordinate); `identity_residual`; `pythagoras_residual` (mass norm); `outputs` (when `output_fn` is given).
  - `.component_history(component, u_fe)` — Reconstruct one component history `(T, n_dof)`.
  - `.summary()` — Text summary.
- 🔧 **`decompose_rom_error(galerkin_rom, surrogate_rom, u_fe, dt, u0=None, v0=None, q0=None, qdot0=None, integrator="newton_newmark", integrator_kwargs=None, norm="mass", output_fn=None)`** ★ — `u_FE - u_S = (u_FE - V q_FE) + (V q_FE - u_G) + (u_G - u_S)` with `q_FE` the mass-weighted projection of the reference; both reduced models start from the same reduced state and use the same integrator. Telescoping, so exact for any norm and any output; in the mass norm `||total||^2 = ||representability||^2 + ||in_span||^2`. The dynamics / force split is path dependent, not orthogonal.

</details>

<a id="mod-cross-configuration-validation-py"></a>

#### 📦 `cross_configuration_validation.py`

Validation harness tying together the neural-operator, reduced-basis-operator and latent-ODE research modules. Needs PyTorch.

Import: `rom_engine.cross_configuration_validation`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 3 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`cross_check_reduced_dynamics(fixture, n_train=40, dt=2e-05, n_steps=2500, F_ext_amplitude=None, seed=0)`** ★ — Line of evidence 1 (see module docstring).
- 🔧 **`cross_check_basis_generalization(fixture_train, fixture_validate, n_train=30, n_pod_modes=3, n_validate_samples=3, seed_train=0, seed_validate=1)`** ★ — Line of evidence 2 (see module docstring) -- own decisive check, re-run as part of this harness so the report from `run_cross_configuration_validation()` below covers all three items together.
- 🔧 **`run_cross_configuration_validation(fixture_train, fixture_validate, **kwargs)`** ★ — Convenience wrapper running both lines of evidence and returning one combined report dict.

</details>

---

---

<a id="part4"></a>

<a id="mod-attractor-py"></a>

#### 📦 `attractor.py`

Poincare/stroboscopic tools and frequency/amplitude sweeps for nonlinear dynamics, with optional multi-process execution (`n_jobs`).

Import: `rom_engine.attractor`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 2 classes &nbsp;·&nbsp; 🔧 7 functions</summary>

- 🔧 **`stroboscopic_sample(t, y, Omega, tol=0.001, min_periods=3, norm_ord=np.inf)`** ★ — Stroboscopic sampling of a trajectory `y(t)` at the forcing period `T = 2*pi/Omega`, with an AUTOMATIC settling check -- NOT a fixed arbitrary discard count.
- 🔧 **`steady_state_amplitude(t, y, Omega, tol=0.001, min_periods=3, norm_ord=np.inf)`** ★ — Steady-state forced-response amplitude(s): `0.5*(max-min)` of the FULL (not stroboscopically decimated) trajectory `y`, evaluated over the LAST fully-settled forcing period (per `stroboscopic_sample()`'s own settling check): the standard per-dof steady-state amplitude definition an FRF curve is built from.
- 🔧 **`midspan_transverse_probe(state, n_nodes, dofs_per_node=3, transverse_dof=1, V=None)`** ★ — Transverse-displacement value at (or nearest) the midpoint node of a rod/beam model, generalized to any node count and dof layout.
- 🔧 **`master_slave_data(t, Q, master=0, slave=1)`** ★ — `Q2` vs `Q1` and `Q2` vs `(Q1, Q1_dot)` extraction from a POD amplitude time series `Q(t)`, for master-slave slow-invariant-manifold plots, where the slaved mode's amplitude is shown as approximately a function of the master mode's amplitude and velocity.
- 🔧 **`dominant_frequency(t, Q_m, n_peaks=1, rtol=1e-06)`** ★ — FFT-based dominant (angular) frequency of a single mode's own amplitude time series `Q_m(t)`, used to show that the slaved mode responds at 2x the master frequency" claim (Section 11) and its Section 7 amplitude-frequency numbers (3067.21 / 25764.58 / 62571.12 rad/s).
- 🧱 **`class SweepPoint(param: float, t: np.ndarray, y: np.ndarray, ydot: 'np.ndarray | None', strobe_t: np.ndarray, strobe_y: np.ndarray, attractor_t: np.ndarray, attractor_y: np.ndarray, discard_periods: int, settled: bool, probe: 'np.ndarray | float | None', is_reduced: bool)`** ★ — One point of a frequency/amplitude sweep: IDENTICAL fields regardless of whether it came from a full-order (FS) FE-model run or a reduced-order (RS) `IntrusiveNonlinearROM` run, which is the whole point of this common layout (direct FS-vs-RS overlay/comparison).
- 🧱 **`class SweepResult(param_name: str, params: np.ndarray, points: list=field(default_factory=list))`** ★ — A whole frequency- or amplitude-sweep: `param_name`/`params` record what was swept, `points` holds one `SweepPoint` per value, in the SAME order as `params`.
  - `.probes()` — Stacked array of `point.probe` across the sweep, shape `(n_points,)` (scalar probes) or `(n_points, ...)`: convenience for plotting an FRF-style curve directly.
- 🔧 **`frequency_sweep(model, Omega_values, **kwargs)`** ★ — Frequency sweep: runs one trajectory per `Omega` in `Omega_values` and stroboscopically samples EACH at that same `Omega` (the natural choice -- the forcing period is `2*pi/Omega`).
- 🔧 **`amplitude_sweep(model, amplitude_values, Omega, **kwargs)`** ★ — Amplitude sweep: runs one trajectory per forcing amplitude in `amplitude_values`, ALL at the SAME forcing frequency `Omega` (needed to define the stroboscopic period, since amplitude alone doesn't).

</details>

<a id="mod-slow-fast-py"></a>

#### 📦 `slow_fast.py`

Slow-fast static condensation of membrane (fast) against bending (slow) coordinates, with the condensed force and Schur-complement tangent.

Import: `rom_engine.slow_fast`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class</summary>

- 🧱 **`class SlowFastROM(Vs, Vf, f_int, tangent_fn)`** ★ — Condensed slow-coordinate model.
  - `.fast_response(q, f_ext=None, p0=None)` — p(q): Newton solve of Vf^T (f_int(Vs q + Vf p) - f_ext) = 0.
  - `.state(q, f_ext=None)`
  - `.reduced_force(q, f_ext=None)`
  - `.reduced_tangent(q, f_ext=None)`
  - `.static_solve(f_ext, q0=None)` — Slow-coordinate static solve Vs^T (f_int(u(q)) - f_ext) = 0 with p(q) condensed out.

</details>

<a id="mod-neural-operator-py"></a>

#### 📦 `neural_operator.py`

Neural operator mapping excitation to the response of nonlinear reduced dynamics (research-grade). Needs PyTorch.

Import: `rom_engine.neural_operator`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 1 function &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`reduced_eom_residual_trajectory(t, q_hist, Lambda, C_r, F_nl_fn, F_ext_hist)`** ★ — Central-difference residual of the mass-normalized reduced EOM

</details>

<a id="mod-parameterized-latent-ode-py"></a>

#### 📦 `parameterized_latent_ode.py`

Parameterised latent ODE trained across a sweep of physical parameters (research-grade). Needs PyTorch.

Import: `rom_engine.parameterized_latent_ode`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`rk4_step(func, t, dt, y, *args)`** ★ — One step of the classical 4-stage, 4th-order Runge-Kutta method for `dy/dt = func(t, y, *args)`.
- 🔧 **`integrate_rk4(func, y0, t, *args)`** ★ — Integrate `dy/dt = func(t, y, *args)` from `y0` over the time vector `t` (not necessarily uniformly spaced -- each step uses its own local `dt`), via repeated `rk4_step()` calls.
- 🧱 **`class CurriculumSchedule(n_steps, n_folds=10)`** ★ — Progressively extends the trained integration horizon as the training loss drops below a tolerance -- the `L-NeuralODE` reference's own stabilization technique for a fully black-box `dz/dt=f(...)`.
  - 🏷️ `.is_full_horizon` *(property)\*
  - `.advance()` — Unconditionally move to the next stage (a no-op once `is_full_horizon` is already True).
  - `.maybe_advance(loss, tol)` — Advance one stage if `loss < tol` and not already at full horizon.

</details>

<a id="mod-reduced-basis-operator-py"></a>

#### 📦 `reduced_basis_operator.py`

Encoder/decoder pair that maps fields sampled at any points to a finite-dimensional reduced-basis representation (research-grade). Needs PyTorch.

Import: `rom_engine.reduced_basis_operator`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 0 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🧱 **`class RegularizedProjectionEncoder()`** ★ — RONOM's `E := (E_phi o M o P_V^lambda)` encoder / optimal- recovery decoder pair (Section 2.3/2.5 of Yang et al. 2025), specialized to a basis built from an EXISTING discrete POD basis (any `pod.PodBasis.V` column, or a bare ndarray) made continuous via per-column RBF interpolation.
  - `.fit(coords, V, kernel='thin_plate_spline', smoothing=1e-08)` — Build the continuous basis representation.
  - `.encode(query_coords, values, reg=1e-06)` — Point samples `{x_i, f_i}` -> latent code `z` (RONOM Eq. 2.5's discretized regularized projection): solves
  - `.decode(z, query_coords)` — Latent code `z` -> field value(s) at `query_coords` (RONOM's own "optimal recovery" decoder, Eq. 2.5's dual side): again, `query_coords` may be ANY points, not just `self.coords`.
  - `.reconstruct(query_coords, values, reg=1e-06)` — encode() then immediately decode() at the SAME points: the direct "how well does this basis explain this data" round-trip check, returned alongside the fitted `z` for convenience.

</details>

<a id="mod-ensemble-uq-py"></a>

#### 📦 `ensemble_uq.py`

Train a model many times from different seeds and report ensemble mean and spread as a cheap uncertainty indicator. Needs PyTorch.

Import: `rom_engine.ensemble_uq`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 1 function &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🧱 **`class EnsembleUQ(model_factory, n_members=5, seeds=None)`** ★ — Trains `n_members` independently-seeded copies of the same model family and reports mean/std across the ensemble at predict time -- a cheap, well-understood epistemic-uncertainty proxy (see this module's own docstring).
  - `.fit(X, y, **fit_kwargs)` — Fits `n_members` fresh model instances, one per seed, each on the SAME (X, y) training data: the ensemble's spread then reflects only the model family's own training stochasticity (random init, mini-batch order, etc.), not a data-sampling effect (bootstrap/bagging ensembles are a different, also legitimate, technique: out of scope here, which is specifically about seed variation).
  - `.predict_all(X)` — Returns (n_members, n_points, n_out): every member's own prediction, un-aggregated (a caller wanting the raw per-member spread rather than just mean/std uses this directly).
  - `.predict_mean_std(X)` — Returns (mean, std), each (n_points, n_out): the ensemble mean prediction and its per-point, per-output-component standard deviation across members (the epistemic-uncertainty proxy itself).
- 🔧 **`neural_surrogate_ensemble(n_modes, q_samples, F_samples, n_members=5, seeds=None, **surrogate_kwargs)`** ★ — Convenience constructor: builds and fits an EnsembleUQ of `NeuralSurrogate` instances (rom_engine's own trainable, seed- sensitive `ReducedForceModel`): the concrete use case for an ensemble (any trainable NN correction is seed-dependent). Requires torch (NeuralSurrogate's own constructor does; this function itself adds no additional torch dependency beyond that).

</details>

<a id="mod-differentiable-correction-py"></a>

#### 📦 `differentiable_correction.py`

Trainable correction term added to a reduced equilibrium residual, calibrated through an adjoint or by residual minimisation. Needs PyTorch (research-grade).

Import: `rom_engine.differentiable_correction`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 1 class &nbsp;·&nbsp; 🔧 2 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`reduced_residual(q, Lambda, F_nl_fn, F_ext, correction=None)`** ★ — R(q) = F_ext - Lambda\*q - F_nl_fn(q) - f_theta(q).
- 🧱 **`class ScalarModalCorrection(n_modes, init=0.0, dtype=None)`** ★ — Simplest trainable correction at reduced-coordinate level: one free scalar per mode, f_theta(q) = theta (constant, independent of q).
  - `.value(q)`
  - `.torch_value(q_t)`
  - `.parameters()`
- 🔧 **`calibrate_reduced_correction_explicit(q_reference, Lambda, F_nl_fn, F_ext, correction, n_epochs=500, lr=0.01, optimizer_cls=None, verbose=False)`** ★ — ROM-level counterpart of fea_engine.differentiable.calibrate_ correction_explicit() -- minimizes

</details>

<a id="mod-torch-linalg-py"></a>

#### 📦 `torch_linalg.py`

Torch-native dense linear algebra helpers (Lyapunov, Sylvester, Gramian square root, balancing) used by the state-space MOR methods. Needs PyTorch.

Import: `rom_engine.torch_linalg`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 4 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`torch_solve_continuous_lyapunov(A, Q, device='cpu', dtype=None)`** — Torch-native solve of A X + X A^T = Q for X -- the SAME equation scipy.linalg.solve_continuous_lyapunov(A, Q) solves, same sign convention, so callers can swap backends with no other change.
- 🔧 **`torch_solve_sylvester(A, B, Q, device='cpu', dtype=None)`** — Torch-native solve of A X + X B = Q for X: the SAME equation scipy.linalg.solve_sylvester(A, B, Q) solves, including its generally-RECTANGULAR case (A is (m, m), B is (p, p), X and Q are (m, p)): same Kronecker-vectorization method as torch_solve_ continuous_lyapunov() above (a genuine generalization of it: the Lyapunov equation is the special case B = A^T, Q symmetric).
- 🔧 **`torch_gramian_square_root(P, device='cpu', dtype=None, jitter_tries=(0.0, 1e-12, 1e-09, 1e-06))`** — Torch-native counterpart of `balanced_truncation._gramian_square_root()`: a factor L with P = L @ L.T, via Cholesky first (with the SAME small jitter ladder for numerical-noise-induced non-positive- definiteness) then an eigh-based fallback (clip negative eigenvalues to zero: expected near-zero-eigenvalue behavior for a nearly uncontrollable/unobservable state, not a numerical failure to hide, exactly as the NumPy version's own docstring explains) if every jittered Cholesky attempt fails.
- 🔧 **`torch_balance_from_gramians(P, Q, device='cpu', dtype=None)`** — Torch-native counterpart of `balanced_truncation._balance_from_gramians()`: the shared square-root balancing step (Gramian square roots, then an SVD of Lq^T Lp), same formulas, same return convention (sigma descending, T, Tinv): but returns plain NumPy arrays (NOT torch tensors).

</details>

<a id="mod-torch-system-bases-py"></a>

#### 📦 `torch_system_bases.py`

Opt-in PyTorch counterparts (`torch_*`) of the modal-derivative, dual-mode, quadratic-manifold, slow-fast, free-interface CMS and mode-sensitivity code, side by side with the NumPy versions; differentiable where noted.

Import: `rom_engine.torch_system_bases`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 3 classes &nbsp;·&nbsp; 🔧 10 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`torch_directional_stiffness_derivative(tangent_fn, direction, u0=None, step=None, length_scale=1.0, rel_step=1e-06, device='cpu')`** — Torch counterpart of `modal_derivatives.directional_stiffness_derivative` (central difference); `tangent_fn` takes and returns tensors.
- 🔧 **`torch_static_modal_derivatives(K, directions, tangent_fn=None, dK=None, u0=None, step=None, length_scale=1.0, rel_step=1e-06, symmetrize=True, device='cpu')`** — Torch counterpart of `static_modal_derivatives`.
- 🔧 **`torch_modal_interaction_weights(q_history, dt=1.0, device='cpu')`** — Torch counterpart of `modal_interaction_weights`: w_ij = integral |q_i q_j| dt, all pairs at once.
- 🔧 **`torch_augment_with_derivatives(modes, theta, pairs=None, M=None, tol=1e-08, max_vectors=None, device='cpu')`** — Torch counterpart of `augment_with_derivatives`.
- 🔧 **`torch_dual_modes(K, M, modes, fom_solver, amplitudes, p=None, dominant=None, n_dual=None, n_keep_per_set=None, tol=1e-10, device='cpu')`** — Torch counterpart of `dual_modes.dual_modes`.
- 🧱 **`class TorchQuadraticManifold(Phi, Omega, M=None, device='cpu')`** — Torch counterpart of `QuadraticManifold`: u = Phi q + 1/2 Omega(q, q).
  - `.map(q)`
  - `.tangent(q)`
  - `.second_derivative(qd)`
  - `.reduced_mass(q)`
  - `.convective_force(q, qd)`
  - `.lift(Q)` — Map columns of Q (m, k) to states (n, k) in one batched call.
- 🔧 **`torch_fit_quadratic_manifold(Phi, snapshots, M=None, ridge=1e-08, device='cpu')`** — Torch counterpart of `fit_quadratic_manifold` (ridge least squares for Omega).
- 🔧 **`torch_manifold_from_derivatives(Phi, theta, M=None, device='cpu')`** — Omega = modal derivatives (tensor or array of shape (n, m, m)).
- 🧱 **`class TorchQuadraticManifoldROM(manifold, f_int, tangent_fn=None)`** — Torch counterpart of `QuadraticManifoldROM` (full internal force only; no ECSW).
  - `.reduced_force(q)`
  - `.static_solve(f_ext, q0=None, tol=1e-09, max_iter=50)`
- 🧱 **`class TorchSlowFastROM(Vs, Vf, f_int, tangent_fn, device='cpu')`** — Torch counterpart of `SlowFastROM`.
  - `.fast_response(q, f_ext=None, p0=None)`
  - `.state(q, f_ext=None)`
  - `.reduced_force(q, f_ext=None)`
  - `.reduced_tangent(q, f_ext=None)`
  - `.static_solve(f_ext, q0=None, tol=1e-09, max_iter=50)`
- 🔧 **`torch_free_interface_cms(K, M, interface, n_modes, method='rubin', device='cpu')`** — Torch counterpart of `cms.free_interface_cms`.
- 🔧 **`torch_reduce_interface(cb_K, cb_M, cb_T, n_interface, n_modes, n_keep, device='cpu')`** — Torch counterpart of `cms.reduce_interface` on the arrays of a Craig-Bampton model (K, M, T, n_interface, n_modes).
- 🔧 **`torch_mode_sensitivities(K, M, dK, dM=None, n_modes=None, gap_tol=1e-08, device='cpu')`** — Torch counterpart of `parametric_modes.mode_sensitivities` (exact, full eigen-decomposition).

</details>

<a id="mod-torch-contact-bases-py"></a>

#### 📦 `torch_contact_bases.py`

PyTorch versions of the dense, differentiable parts of the contact modules. Import this module explicitly; its functions are not exported by the package.

Import: `rom_engine.torch_contact_bases`.

<details markdown="1"><summary><b>Show API</b> &nbsp;·&nbsp; 🧱 0 classes &nbsp;·&nbsp; 🔧 5 functions &nbsp;·&nbsp; 🔥 uses PyTorch</summary>

- 🔧 **`torch_nonneg_dual_basis(snapshots, rank, n_iter=500, tol=1e-09, device='cpu')`** — Torch HALS NMF with the NNDSVDa start.
- 🔧 **`torch_fit_spd_operators(X, A, F, max_iter=200, floor=1e-08, device='cpu')`** — Torch counterpart of `operator_inference.fit_spd_operators`: unconstrained least squares first; if that is not SPD, Cholesky-parametrised refinement by L-BFGS on the data residual.
- 🔧 **`torch_joint_interface_modes(Kbb, Mbb, joint, n_modes, device='cpu')`** — Torch counterpart of `interface_reduction.joint_interface_modes` on the boundary block of a Craig-Bampton model.
- 🔧 **`torch_gram_schmidt_interface_modes(mode_sets, interface, tol=1e-08, weights=None, n_keep=None, device='cpu')`** — Torch counterpart of `interface_reduction.gram_schmidt_interface_modes`.
- 🔧 **`torch_reidentify_polynomial_force(M_r, C_r, K_r, q, qd, qdd, f_ext, orders=(2, 3), device='cpu')`** — Torch counterpart of `rubin_dual_basis.reidentify_polynomial_force` (least squares; differentiable).

</details>

---

# ⚠️ Part 4 — Conventions and gotchas

### Data contracts and shapes

| Array | Shape and type | Convention |
|---|---|---|
| `Mesh.nodes` | `(n_nodes, dim)`, floating point | One row per node. `dim` is 1, 2 or 3. |
| `Mesh.elements` | `(n_elements, nodes_per_element)`, integer | Node indices are 0-based. Every row has the same width. The node order is the one the element class documents. |
| `MultiBlockMesh` | one element array per block | Use this when one mesh mixes element widths, for example triangles and quadrilaterals. |
| `U`, `F` | `(n_dof,)` | Flat and node-major: the global index of local DOF `comp` at node `node` is `dofs_per_node * node + comp`. |
| snapshots for `PodBasis.fit` | `(n_dof, n_snapshots)` | Each column is one state. The length is the length of that state: the full `FESystem.n_dof` in E5, or the free-DOF count in E6 and E7. |
| `FieldSeries` | `(n_steps, n_dof)` by default | `FESystem.series(..., axis=0)` keeps that layout. ROM snapshots use the column layout above. |
| ROM `K`, `M`, `F` | plain arrays | Same length as the snapshots used for the basis. E5 passes the full `sys_.K`, `sys_.M` and `sys_.F`. E6 and E7 keep the free-DOF block listed by `FESystem.free_dofs`. |

- **Units:** the packages are unit-agnostic. Use one consistent system (SI is used throughout the examples).
- **Degrees of freedom:** `FESystem.n_dof` counts all nodes; `fix_dofs(nodes, [dof indices])` constrains per node; `free_dofs` lists what remains. ROM functions expect plain arrays, usually the free-DOF blocks of K, M and F.
- **Load first or constrain first:** `add_nodal_force` accumulates into `sys.F`. Reset `sys.F[:] = 0.0` between load cases (E5 does this).
- **Backends:** SciPy/NumPy is the default everywhere. `backend="torch"` and `device="cuda"` are opt-in and need PyTorch; asking for torch without it raises `ImportError` immediately. See the "Multi-core, CPU and GPU" section of `USER_GUIDE.md`.
- **Optional dependencies:** PyTorch (autograd, GPU, neural/research modules, topology optimisation), `meshio` (mesh file I/O), `matplotlib` (plotting), `pyvista` (3-D visualization, `pip install fea_engine[viz]`). A plain `import fea_engine` / `import rom_engine` needs none of them.
- **Aliases and constants at the top level:** `grading_plan` is `grading.plan`, `grading_graded_partition` is `grading.graded_partition`, `certified_error_bound_lp` is `scm_lp.certified_error_bound` (renamed on import to avoid a clash with `scm.certified_error_bound`), `phase_field_run_displacement_control` is `phase_field.run_displacement_control`. Registries and defaults exported from the top level: `ELEMENT_REGISTRY`, `CONSTITUTIVE_REGISTRY`, `ROTATIONAL_DOF_ELEMENTS`, `DEFAULT_GROWTH_RATIO` (`fea_engine`) and `KERNEL_REGISTRY` (`rom_engine`). Submodules (`solver`, `mesh`, `material`, ...) are importable by name too.
- **2-D Hertz indent:** the approach of a cylinder into an *infinite* half-space is not unique (log kernel). `indent_hertz_cylinder` prescribes δ on a *finite* block, reads P from the reactions, and compares a and p(x) to Johnson at that P. Do not compare δ to a half-space formula.
- **Private names:** anything starting with an underscore is internal and not listed. Docstrings in the source are the authority for edge cases.
> [!WARNING]
> **Research-grade modules:** the neural-operator, latent-ODE, reduced-basis-operator, ensemble-UQ and differentiable-correction modules are prototypes; treat their results as experimental and validate against a full-order solve.

> [!IMPORTANT]
> **Validation habit:** compare any reduced result with one full-order solve before trusting it (E5, E6 and E7 show how).

### 📦 Contact (summary)

- `fea_engine`: `solve_lcp`, `lcp_active_set`, `lcp_lemke`, `lcp_projected_gauss_seidel`, `solve_contact_static`, `solve_contact_static_sparse`, `solve_contact_dynamics`, `solve_contact_newton`, `ContactResult`, `ContactDynamicsInfo`, `contact_complementarity_residual`, `dual_mortar_operator`, `MortarTie2D`, `NodeToSurfaceContact3D`, `closest_point_on_triangle_3d`, `find_contact_pairs_3d`. Hertz/wedge: `indent_hertz_cylinder`, `indent_wedge`, `e_star`, `hertz_line_pressure`, `wedge_pressure` (`contact_hertz.py`, gallery `fea_17`).
- `rom_engine`: `nonneg_dual_basis`, `svd_dual_basis`, `ContactROM` (with `solve_dynamic`), `ContactROMDynamicResult`, `solve_reduced_contact`, `greedy_contact_sampling` (trajectory snapshots, `rel_tol`, `pass_round`), `trajectory_indicator`, `linear_basis_schedule`, `contact_condition_indicator`, `ContactConditionIndicator`, `fit_contact_aware_ecsw`, `complete_constraint_elements`, `reconstruct_contact_forces`, `rank_deficiency`, `enrich_basis_for_constraints`, `solve_reduced_contact_newton`, `PartitionedModel`, `nonlinearity_indicator`, `nonlinearity_indicator_batched`, `select_nonlinear_elements`, `contact_errors`, `max_normalised_error`. See each docstring for signatures.
- `rom_engine` (frictional joints, interface reduction, component models): `JenkinsContact`, `ForcedHBM`, `PolynomialForce`, `forced_response_continuation`, `equivalent_resonance`, `equivalent_properties_vs_force`, `dual_craig_bampton`, `couple_dual`, `joint_interface_modes`, `jim_craig_bampton`, `gram_schmidt_interface_modes`, `interface_reduced_craig_bampton`, `fourier_interface_basis`, `multistage_fourier_basis`, `trial_vector_derivative_basis`, `natural_frequency_errors`, `mac_matrix`, `mac_diagonal`, `legendre_interface_parametrisation`, `component_snapshots`, `ComponentBasis`, `ReducedAssembly`, `static_coupling`, `lstsq_coupling`, `craig_bampton_transformation`, `fit_spd_operators`, `infer_contact_operators`, `OperatorInferenceModel`, `JointElementSet`, `fit_harmonic_ecsw`, `harmonic_training_matrix`, `HyperReducedJointForce`, `residual_error_indicator`, `rubin_dual_basis`, `select_by_representation_error`, `physical_contact_basis`, `reidentify_polynomial_force`, `compare_contact_models`, `format_contact_comparison`. Opt-in, not exported: `rom_engine.torch_contact_bases`.
