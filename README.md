<div align="center">

# computation-suite

**From-scratch finite element analysis and reduced-order modeling in Python**

![fea_engine](https://img.shields.io/badge/fea__engine-1.2.0-2563eb?style=for-the-badge)
![rom_engine](https://img.shields.io/badge/rom__engine-0.4.0-7c3aed?style=for-the-badge)
![python](https://img.shields.io/badge/python-3.9+-3776ab?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-1.22+-013243?style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-1.8+-0054a6?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-optional-ee4c2c?style=for-the-badge)
![license](https://img.shields.io/badge/license-MIT-16a34a?style=for-the-badge)

[![Read the book online](https://img.shields.io/badge/%F0%9F%93%96_Read_the_book_online-1f3a5f?style=for-the-badge)](https://abhi2k16.github.io/fea-rom-computation-suite/)
[![user_guide](https://img.shields.io/badge/user__guide-2563eb?style=for-the-badge)](https://abhi2k16.github.io/fea-rom-computation-suite/USER_GUIDE.html)
[![API_Reference](https://img.shields.io/badge/API__Reference-7c3aed?style=for-the-badge)](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html)

[**🔗 github.com/abhi2k16/fea-rom-computation-suite**](https://github.com/abhi2k16/fea-rom-computation-suite) &nbsp;|&nbsp; [⬇️ Clone](#clone) &nbsp;|&nbsp; [🚀 Quick start](#s-3) &nbsp;|&nbsp; [📖 User guide](https://abhi2k16.github.io/fea-rom-computation-suite/USER_GUIDE.html) &nbsp;|&nbsp; [📘 API reference](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html)

</div>

A from-scratch, NumPy/SciPy-native finite element and reduced-order modeling
toolkit for structural mechanics, with an optional PyTorch layer for GPU
acceleration and automatic differentiation.

The examples and module notes check numerical results against an independent
reference: a closed-form solution, a second numerical method, or a conservation
law. Nothing here is a wrapper around a commercial solver.

<a id="book"></a>

## 📖 The book

> ### [Implementing Reduced-Order Modeling In Computational Mechanics](https://abhi2k16.github.io/fea-rom-computation-suite/)
> **Theory, Algorithms, and From-Scratch Implementation in Python**, by Abhijeet Kumar
>
> Companion book, free to read online: 22 chapters and 5 appendices on the theory, algorithms and Python implementations behind the packages, with verification and comparison with experiments.
>
> **👉 [abhi2k16.github.io/fea-rom-computation-suite](https://abhi2k16.github.io/fea-rom-computation-suite/)**
>
> [Getting started](https://abhi2k16.github.io/fea-rom-computation-suite/getting-started.html) · [Table of contents](https://abhi2k16.github.io/fea-rom-computation-suite/index.html#table-of-contents) · [Examples gallery](https://abhi2k16.github.io/fea-rom-computation-suite/gallery/index.html) · [Corrections](https://abhi2k16.github.io/fea-rom-computation-suite/corrections.html)

The book is not under the MIT License; see [License](#s-11).

## 🧭 Contents

| # | Section |
|---|---|
| 1 | 📖 [The book](#book) |
| 2 | 🎨 [At a glance](#glance) |
| 3 | 📦 [Packages](#s-1) |
| 4 | ⚙️ [Install](#s-2) |
| 5 | 🚀 [Quick start](#s-3) |
| 6 | 🔄 [A typical workflow](#s-4) |
| 7 | 🧲 [Contact module](#contact) |
| 8 | 💥 [Fracture and delamination](#fracture) |
| 9 | 🖼️ [Example gallery](#gallery) |
| 10 | 🧪 [Examples](#s-6) |
| 11 | ⚡ [Important note: batched kernels and vectorised assembly](#batched) |
| 12 | 🖥️ [CPU, multi-core and GPU](#s-5) |
| 13 | 📚 [Documentation](#s-7) |
| 14 | 🗂️ [Repository layout](#s-8) |
| 15 | ✅ [Tests](#s-9) |
| 16 | ⚠️ [Notes and limits](#s-10) |
| 17 | 📄 [License](#s-11) |

---

<a id="glance"></a>

## 🎨 At a glance

### Workflow overview

<div align="center">
<img src="docs/images/architecture.png" alt="How fea_engine and rom_engine fit together: model definition, FESystem, analyses, fracture and delamination, and results in fea_engine; snapshots, reduced basis, reduced models and fast online use in rom_engine; K, M, C, F passed as plain arrays; optional PyTorch" width="900">
</div>

`fea_engine` turns a model definition into assembled matrices through `FESystem` and runs the analyses. Its only output to `rom_engine` is a set of plain arrays `K, M, C, F`, so `rom_engine` also accepts matrices from any other source. `rom_engine` builds a basis from full-order snapshots once (offline) and then evaluates reduced models per query (online). The dashed arrow is the check of a reduced model against the full model on unseen inputs (`validate_rom`). PyTorch is optional and used by both packages. This is the same figure as Figure 1 of the accompanying paper; its LaTeX source is `docs/images/architecture.tex`.

### Package map


```mermaid
flowchart TB
    subgraph FE["🏗️ fea_engine - full-order model"]
        direction TB
        MAT["Material<br/>Section"] --> SYS
        MSH["Mesh<br/>Geometry"] --> SYS
        ELM["Elements<br/>truss · beam · solid<br/>plate · shell · contact"] --> SYS
        SYS["<b>FESystem</b><br/>assemble K, M, F<br/>loads · constraints"]
        SYS --> A1["Static"]
        SYS --> A2["Modal<br/>Buckling"]
        SYS --> A3["Harmonic<br/>Random vibration"]
        SYS --> A4["Transient"]
        SYS --> A5["Nonlinear<br/>Newton · arc-length<br/>plasticity · contact"]
        MSH --> A6["Fracture<br/>cohesive · phase field<br/>delamination"]
    end
    subgraph RE["📉 rom_engine - reduced model"]
        direction TB
        POD["POD basis"] --> PRJ["Galerkin<br/>Affine sweeps<br/>Frequency ROM"]
        SSM["State-space MOR<br/>balanced truncation<br/>Krylov · SOAR · Hankel"]
        NLR["Nonlinear ROMs<br/>RBF · ICE · intrusive · NNM"]
        IDN["Loewner<br/>identification"]
    end
    SYS -- "snapshots" --> POD
    SYS -- "K, M, C" --> SSM
    SYS -- "K, M, F" --> NLR
    TCH[("🔥 PyTorch (optional)<br/>CPU · GPU · autograd")]
    FE -.-> TCH
    RE -.-> TCH
    classDef fea fill:#2563eb,stroke:#1e40af,color:#fff
    classDef rom fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef out fill:#0f766e,stroke:#115e59,color:#fff
    classDef torch fill:#ee4c2c,stroke:#b91c1c,color:#fff
    class SYS,MAT,MSH,ELM fea
    class POD,PRJ,SSM,NLR,IDN rom
    class A1,A2,A3,A4,A5,A6 out
    class TCH torch
```

### What is inside

```mermaid
mindmap
  root((computation-suite))
    fea_engine
      Elements
        Truss, Beam, Solid
        Plate, Shell, Contact
      Analyses
        Static, Modal, Buckling
        Harmonic, Random vibration
        Transient
      Nonlinear
        Large displacement
        Plasticity, Hyperelasticity
        Arc-length, Contact
      Fracture
        Stress intensity, Cohesive
        Phase field
        Delamination tests
      Tools
        Meshing and grading
        Adaptive refinement
        Topology optimisation
    rom_engine
      Projection
        POD, Galerkin, Affine
      Frequency domain
        Greedy training
        Certified error bounds
      State space
        Balanced truncation
        Krylov, SOAR, Hankel
      Nonlinear
        RBF, ICE, Intrusive
        Normal modes
      Identification
        Loewner
    PyTorch layer
      GPU solves
      Autograd tangents
      Neural operators
```

### Why reduce a model: offline once, online many times

```mermaid
flowchart LR
    subgraph OFF["🧮 Offline - once, expensive"]
        direction LR
        a["Full-order solves<br/>at sampled loads / parameters"] --> b["Snapshot matrix"] --> c["POD basis V"] --> d["Project K, M, F<br/>into small operators"]
    end
    subgraph ON["⚡ Online - many times, cheap"]
        direction LR
        e["New load or<br/>parameter value"] --> f["Reassemble<br/>tiny matrix"] --> g["Solve r x r<br/>system"] --> h["Expand<br/>x = V q"]
    end
    d --> f
    classDef off fill:#b45309,stroke:#92400e,color:#fff
    classDef on fill:#15803d,stroke:#166534,color:#fff
    class a,b,c,d off
    class e,f,g,h on
```

End-to-end timing of `two_region_beam_rom.py`, recorded in the user guide: 120-element beam, 10 training snapshots, 10-mode basis, 500-point parameter sweep, maximum relative tip error 1.51e-3. These are whole-script times for that sweep on the machine used for the current guide, not element-kernel times, and the milliseconds change on another machine:

```text
Full-order   7908.41 ms
Reduced-order  27.56 ms    287.0x faster for the online sweep
```

The example gallery, including the contact examples, follows the contact module section below.

<a id="s-1"></a>

## 📦 Packages

| Package | Purpose |
|---|---|
| [`fea_engine`](fea_engine/README.md) | Full-order finite element package: static, dynamic and geometrically nonlinear analysis, with extensible materials, elements, loads and solvers. |
| [`rom_engine`](rom_engine/README.md) | Reduced-order modeling on plain arrays. It works with `fea_engine` and also with matrices from any other source. |

The two work together: build K, M and F with `fea_engine`, then hand those
plain arrays to `rom_engine`. `rom_engine` needs nothing from `fea_engine` at
run time (the `fea` extra only installs it for the examples and tests).

### What `fea_engine` covers

- **Elements:** trusses (linear, large-displacement, plastic); 2-D and 3-D beams (Euler-Bernoulli, corotational, geometrically exact Reissner); plane stress/strain triangles and quadrilaterals (linear and quadratic); 3-D solids (hexahedra and tetrahedra, linear and quadratic, B-bar); Mindlin plates; MITC shells (linear, corotational, director-based); contact elements (gap, node-to-segment, with friction).
- **Analyses:** static, linear buckling, modal, harmonic / frequency sweep, random vibration (PSD), implicit and explicit transient, nonlinear static with load stepping, displacement control, arc-length and Koiter-Newton, nonlinear transient (Newmark-Newton).
- **Nonlinearity:** large displacement and rotation, J2 plasticity (isotropic and kinematic hardening), Neo-Hookean hyperelasticity, penalty and Lagrange-multiplier contact.
- **Fracture and delamination:** stress intensity factors and J-integral, cohesive elements and laws with adaptive insertion, phase-field models (AT1, AT2, PF-CZM; static, dynamic, adaptive), and a sharp-interface delamination model compared with DCB, ENF and MMB experiments. See [Fracture and delamination](#fracture).
- **Mesh and loads:** structured mesh generators (lines, rectangles, boxes, with holes and notches), graded meshes, multi-block meshes, reading Abaqus, Gmsh and Ansys meshes with their named sets (other formats through `meshio`), 3-D contour, deformed-shape, animation, slice and full-vs-reduced comparison plots (`pyvista`, optional), edge and face pressure loads by quadrature, adaptive refinement with error estimators.
- **Homogenization:** effective stiffness of 2-D and 3-D unit cells, for example a ply from its fibres and epoxy (`UnitCell`, `fibre_cell_mesh`; [User Guide](USER_GUIDE.md#s-17e)).
- **Mesh for cracks:** rings around a crack tip (`crack_tip_rings`) and refinement while a crack grows (`phase_field_run_adaptive`); [which mesh for which crack](USER_GUIDE.md#s-17o).
- **Cracked parts:** is a crack tolerable, at which length does the part fail, and how many load cycles remain (`FailureDiagram`, `fatigue_life`; [User Guide](USER_GUIDE.md#s-17n), [examples](fea_engine/examples/cracked_parts/)).
- **Matrix and fibres that crack on their own:** one damage field per constituent, so that fibres bridge a crack in the matrix (`MultiPhaseFieldFE`; [User Guide](USER_GUIDE.md#s-17m)).
- **Viscoelasticity:** creep and relaxation of structures and of composite unit cells, generalised Maxwell material ([User Guide](USER_GUIDE.md#s-17f)).
- **Viscoplasticity:** permanent deformation that depends on loading speed, Norton creep and cyclic hardening, for structures and composite unit cells ([User Guide](USER_GUIDE.md#s-17g)). Checked against tests on four epoxies, with clear limits (creep at high stress, shear against tension): [validation](fea_engine/examples/epoxy_validation/README.md).
- **Epoxy model:** relaxation that speeds up with stress and depends on pressure, checked against tests on four resins ([User Guide](USER_GUIDE.md#s-17h)).
- **Cracks in 3-D solids:** phase field for bricks and tetrahedra, also for plies (`PhaseFieldFE3D`; [User Guide](USER_GUIDE.md#s-17k)).
- **Delamination in 3-D:** cohesive interfaces with curved crack fronts (`DelaminationFE3D`; [User Guide](USER_GUIDE.md#s-17j)).
- **Ply cracks that start a delamination:** both models together in 3-D (`CrackedLaminateFE3D`; [User Guide](USER_GUIDE.md#s-17l)).
- **Ply strength:** unit cells whose fibre bond can open, slide and rub (`BondedCell`), and epoxy between them can soften and crack (`CrackingMaterial`; [User Guide](USER_GUIDE.md#s-17i)).
- **Performance and GPU:** opt-in batched nonlinear element kernels (Quad4/Hex8/Hex20/Tet10 total-Lagrangian), sparse Newton path, batched contact sets and hyper-reduction hooks (`fea_engine/docs/batched_nonlinear_kernels_plan.md`), vectorised assembly, sparse and iterative solvers (CG with Jacobi/SSOR preconditioning), batched multi-load solves, torch CPU/GPU solve backends, autograd tangents, topology optimisation.

### What `rom_engine` covers

- **Projection ROMs:** POD basis (optionally mass-weighted) and Galerkin reduction for static, modal and transient problems; affine parametric decomposition for fast parameter sweeps.
- **Frequency-domain ROMs:** modal/POD/greedy bases, frequency response, random-vibration response, and certified error bounds (SCM).
- **Systems-and-control reduction:** balanced truncation (plain and frequency-weighted), singular perturbation, optimal Hankel-norm approximation, Krylov and second-order (SOAR) moment matching, passivity checks.
- **Non-intrusive identification:** Loewner-pencil modal identification with cross-ROM stability screening.
- **Nonlinear structural ROMs:** RBF-surrogate and polynomial (ICE-style) models, intrusive projection of nonlinear internal forces, membrane expansion, exact membrane condensation for thin shells with a closed-form (STEP) cubic force, output-oriented mode selection, nonlinear normal mode backbone curves.
- **Training tools:** optimal Latin hypercube sampling, dataset coverage diagnostics, comparison metrics.
- **Research-grade (PyTorch):** neural operators, parameterised latent ODEs, reduced-basis operators, differentiable correction, ensemble uncertainty. These are prototypes. The `rom_engine` items listed before this line are the supported reduction methods.

The lists above are the package map. The user guide has the workflows, and the API reference has every public name.

<a id="s-2"></a>

## ⚙️ Install

**Repository:** <https://github.com/abhi2k16/fea-rom-computation-suite>

<a id="clone"></a>

### Clone the repository

Requires [Git](https://git-scm.com/downloads) and Python 3.9 or newer.

```bash
git clone https://github.com/abhi2k16/fea-rom-computation-suite.git
cd fea-rom-computation-suite
```

Using SSH instead (if you have a key set up with GitHub):

```bash
git clone git@github.com:abhi2k16/fea-rom-computation-suite.git
```

Create an isolated environment (recommended), then install both packages in editable mode so changes to the source take effect immediately:

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate

# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Anaconda: `conda create -n fea-rom python=3.11` then `conda activate fea-rom`.

To update an existing clone later: `git pull` from the repository folder.

### Install the packages

```
pip install -e fea_engine
pip install -e rom_engine
```

With the optional extras (plotting, tests, and the `fea` link for the ROM examples):

```
pip install -e "fea_engine[plot,dev]"
pip install -e "rom_engine[fea,dev]"
```

Python 3.9 or newer. Required: NumPy 1.22+ and SciPy 1.8+.

Check the install:

```
python -c "import fea_engine, rom_engine; print(fea_engine.__version__, rom_engine.__version__)"
```

**Optional dependencies**

| Need | Install |
|---|---|
| Plotting | `matplotlib` (the `plot` extra of `fea_engine`) |
| Other mesh formats, writing meshes | `pip install meshio` |
| 3-D visualization (contours, deformed shape, animation, slices, ROM comparison, VTK export) | `pip install pyvista imageio` (the `viz` extra of `fea_engine`) |
| PyTorch, CPU only | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| PyTorch, NVIDIA GPU | `pip install torch --index-url https://download.pytorch.org/whl/cu126` (match the `cuXXX` to your driver) |

There is no generic `[torch]` extra on purpose, because the right wheel depends
on your hardware. A plain `import fea_engine` or `import rom_engine` never
needs torch, matplotlib or pyvista. See `USER_GUIDE.md` for known torch problems
(Pascal GPUs, the OpenMP error on Windows with Anaconda).

<a id="s-3"></a>

## 🚀 Quick start

A 0.4 x 0.2 m steel plate, clamped on the left and loaded on the right:

```python
import numpy as np
from fea_engine import Material, D_plane_stress, Quad4PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh

mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
mesh = rectangle_mesh(Lx=0.4, Ly=0.2, nx=24, ny=12)
sys = FESystem(mesh, Quad4PlaneStress(), thickness=0.02)
sys.assemble_stiffness(D_plane_stress(mat), thickness=0.02)

tip = mesh.nodes_on_line(axis=0, value=0.4)
sys.add_nodal_force(tip, dof_index=1, total_force=-20000.0)
sys.fix_dofs(mesh.nodes_on_line(axis=0, value=0.0), [0, 1])

U = sys.solve_static()          # mean tip deflection about -1.797e-4 m
```

Every `fea_engine` problem has the same shape: **material, mesh, element,
`FESystem`, then assemble, apply loads and constraints, solve.** Swap the
element or the `solve_*` call and the rest stays the same.

Then reduce it. This continues the plate above. The mass matrix uses the plane-stress density matrix `rho I`. Each snapshot column is a full-order solve with a random transverse and axial tip load. The snapshots therefore contain two independent shapes, and two modes are kept:

```python
from rom_engine import PodBasis, GalerkinROM

sys.assemble_mass(mat.rho * np.eye(2))
rng = np.random.default_rng(0)
snaps = np.zeros((sys.n_dof, 8))
for i in range(8):
    sys.F[:] = 0.0
    sys.add_nodal_force(tip, dof_index=1, total_force=-20000.0 * rng.uniform(0.5, 1.5))
    sys.add_nodal_force(tip, dof_index=0, total_force=20000.0 * rng.uniform(-1.0, 1.0))
    snaps[:, i] = sys.solve_static()
basis = PodBasis().fit(snaps, n_modes=2, M=sys.M)
rom = GalerkinROM(basis).reduce_system(sys.K, M=sys.M, F=sys.F)
x_full, q = rom.solve_static()  # 650 unknowns reduced to 2
U = sys.solve_static()
print(len(q), sys.n_dof, np.abs(x_full - U).max() < 1e-10 * np.abs(U).max())
# 2 650 True   (same load as the last snapshot)
```

The [user guide](USER_GUIDE.md) and the [API reference](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html) have further runnable examples: natural frequencies, a nonlinear beam, affine sweeps, frequency
response and balanced truncation, each with the output it printed. The Markdown source of the API reference is [API_REFERENCE.md](API_REFERENCE.md).

<a id="s-4"></a>

## 🔄 A typical workflow

1. **Full-order model (`fea_engine`):** mesh, material, element, loads, constraints, solve. Check one result against a hand calculation or analytic solution.
2. **Snapshots:** solve at a handful of load levels or parameter values (`solve_batched` reuses one factorisation for many loads).
3. **Reduce (`rom_engine`):** POD basis, then Galerkin projection. For parameter sweeps add `AffineDecomposition`; for dynamics try modal or frequency-domain ROMs.
4. **Verify:** compare the reduced answer with a full-order solve at points not used for training. The packages report energy captured, residuals and, for some methods, certified error bounds.
5. **Use online:** run the small reduced model thousands of times for design sweeps, optimisation or uncertainty studies.

<a id="contact"></a>

## 🧲 Contact module

Unilateral (frictionless) contact is solved exactly with Lagrange multipliers, in both packages, on plain arrays and without an element class:

```
K u = f + Bᵀλ,    B u − c ≥ 0,    λ ≥ 0,    λ·(B u − c) = 0
```

`fea_engine` solves the full-order problem; `rom_engine` reduces it (a POD basis for the displacements, a non-negative basis for the contact forces) and never imports `fea_engine`. This exact solve is frictionless. Frictional contact is a separate penalty formulation, in the gap and node-to-segment elements.

### `fea_engine`: contact modules, elements and methods

| Module | What it provides |
|---|---|
| `contact_solvers.py` | Dense `solve_contact_static` (`active_set`, `lemke`, `pgs`, `pdas`), `solve_contact_newton`, `solve_contact_dynamics`, and sparse `solve_contact_static_sparse` with routes `reduced`, `saddle` and `condensed` |
| `contact_solvers.py` | BDF2 contact dynamics, `scheme="bdf2"`, with `ContactDynamicsInfo`. The default scheme remains `two_step` |
| `elements/scalar.py` | `Quad4Laplace`: 4-node scalar element used by the membrane contact examples |
| `elements/contact.py` | Penalty contact: `GapContactPenalty`, `GapContactCurvedFriction`, `NodeToSegmentContact2D`, `NodeToSegmentContact2DFriction` |
| `contact_batch.py` | `ContactSet2D`, `ContactSet3D`: penalty contact for many pairs at once |
| `nonlinear_solver.py` | `solve_contact_lagrange_static` for one node |

### `rom_engine`: contact modules and methods

| Module | What it provides |
|---|---|
| `contact_dual_basis.py` | `ContactROM`, including `solve_dynamic` for a reduced BDF2 loop, and `ContactROMDynamicResult` |
| `contact_greedy.py` | `greedy_contact_sampling` and `ContactConditionIndicator` for choosing contact snapshots |
| `complementarity.py` | `lcp_lemke`, `lcp_active_set`, `solve_lcp`, `solve_reduced_contact` |
| `contact_hyper_reduction.py`, `contact_rid.py`, `domain_partition.py` | Contact-aware ECSW, hyper-reduction on a reduced integration domain, and static condensation |
| `contact_comparison.py`, `contact_validation.py` | Comparison of reduced contact models and error metrics |
| `friction_contact_models.py`, `torch_contact_bases.py` | Dry-friction elements for harmonic balance, and PyTorch counterparts of the dense contact bases |

### What was measured

| Claim | Measured | Where |
|---|---|---|
| The sparse routes agree with the dense solvers | differences 5.4e-16 to 1.3e-15 on the 361 to 3,481-unknown membrane obstacle problems of the gallery; 7.4e-15 between the two sparse routes at 39,601 unknowns | `fea_09`; `fea_engine/tests/sparse_contact_timing.py` |
| The sparse routes scale | 39,601 unknowns, 9,425 active constraints, 30 iterations: `reduced` 4.5 s, `saddle` 7.6 s (12-CPU Windows machine); the dense route was not run (it needs about 25 GB) | `sparse_contact_timing.py` |
| Sparse beats dense where both fit | 3,481 unknowns: `reduced` 0.17 s, `saddle` 0.22 s, dense 3.97 s (sandbox, 2 CPUs) | `fea_09` figure |
| BDF2 is second order | free-membrane error at t = 2: 1.15e-2 / 2.96e-3 / 7.2e-4 for dt = 0.01 / 0.005 / 0.0025, observed order 1.96 and 2.03; `two_step` 0.162 / 0.0859 / 0.0454, order 0.92 | `fea_10` |
| BDF2 is not contact-stabilised | bar impact, h = 0.002: energy rises to 1.0060 of the initial value (up to 0.72% in the test suite), ends at 0.976; `two_step` never exceeds 1.000 and ends at 0.938. The BDF2 wall force shows spikes during the impact | `fea_10` |
| Complete bases reproduce the full order | reduced BDF2 trajectory equals the full-order one to 3.3e-11 | `rom_engine/tests/test_contact_dynamic_rom.py` |
| The reduced dynamic model is accurate | 324 DOFs, 120 steps, up to 54 active constraints: relative error 0.81% / 0.20% / 0.023% for p = p_λ = 10 / 30 / 40; reduced contact conditions hold (KKT residual at most 2.7e-18) | `rom_07` |
| Greedy sampling beats random sampling (static) | mean error on six held-out obstacles with 2 / 4 / 6 / 8 snapshots: greedy 4.75 / 1.55 / 1.23 / 0.82%, random median 7.37 / 2.94 / 2.11 / 1.63% | `rom_07` |
| The cached indicator is cheap | 0.04 to 0.45 ms per call up to 40,000 constraints; the reference function took 3.3 s at 2,500 | `rom_engine/tests/contact_indicator_timing.py` |

Times come from one run on one machine and are not asserted by any test. Not covered: friction in the multiplier solvers, Newmark contact dynamics, parametric prediction of the dynamic ROM, a dense-route run at 39,601 unknowns. Convergence of the active-set iteration is not guaranteed when `K` is not an M-matrix. The user guide has the contact workflow.

### Tests

| File | Tests | Covers |
|---|---|---|
| `fea_engine/tests/test_contact_solvers_sparse.py` | 28 | routes against dense solvers on six obstacles, failure reports, fallback, warm start, memory guard |
| `fea_engine/tests/test_quad4_laplace.py` | 17 | element matrices, patch test on distorted meshes, Poisson convergence, membrane eigenvalues |
| `fea_engine/tests/test_contact_dynamics_bdf2.py` | 14 | order of accuracy, contact conditions at every step, impact, input checks |
| `rom_engine/tests/test_contact_dynamic_rom.py` | 13 | complete bases against full order, KKT guard, warm start, POD + NMF accuracy |
| `rom_engine/tests/test_contact_greedy.py` | 13 | greedy selection (three of the 13 predate this work), trajectories, `rel_tol`, `pass_round` |
| `rom_engine/tests/test_contact_indicator.py` | 37 | `ContactConditionIndicator` routes against the reference |

Those contact test files passed on the author's machine. The later full-suite result is in [Tests](#s-9): on 2026-12-26 neither package had a failing test.

<a id="fracture"></a>

## 💥 Fracture and delamination

The fracture framework includes linear-elastic fracture mechanics, cohesive-zone modelling, phase-field fracture, and interface delamination, in 2-D and, for phase-field fracture and cohesive delamination, in 3-D. Each formulation has its own range of use. Validation results and known limits are listed with the implementations.

| Module | Use it for |
|---|---|
| `fracture.py` | Stress intensity factors and J-integral of a given crack (linear elastic) |
| `fracture_assessment.py` | Stress intensity factors of common cracks from formulas, yielding at the crack tip, check whether K may be used, failure assessment diagram |
| `crack_growth.py` | Fatigue crack growth: load cycles until a crack becomes critical |
| `elements/cohesive.py`, `materials/cohesive_laws.py`, `delamination.py`, `interface_insertion.py` | Cohesive interface elements and laws, DCB models, interfaces inserted while the crack grows |
| `phase_field.py` | Cracks that choose their own path: AT1, AT2 and cohesive (PF-CZM) models; staggered, Newton or BFGS solvers |
| `phase_field_anisotropic.py` | Cracks inside a ply: orthotropic stiffness and toughness that depends on direction |
| `phase_field_multi.py` | One damage field per constituent: a cracked matrix bridged by unbroken fibres |
| `phase_field_dynamic.py`, `phase_field_adaptive.py`, `phase_field_benchmarks.py` | Dynamic fracture, adaptive refinement, standard benchmarks |
| `phase_field_delamination.py`, `phase_field_effective_toughness.py` | DCB, ENF and MMB with a weak band, and the band toughness that gives the right energy |
| `phase_field_sharp_interface.py`, `phase_field_condensed.py` | Delamination along a known interface: accurate load curves, separate mode I and mode II toughness, fast solver |
| `phase_field_specimens.py` | Real test specimens: orthotropic arms, MMB lever, toughness that rises with crack growth |
| `phase_field_3d.py` | Phase-field cracks in bricks and tetrahedra |
| `cohesive_3d.py` | 3-D cohesive interfaces and delamination with curved crack fronts |

**Which one?** For a crack on a known interface, such as a delamination, use the sharp-interface model. For a crack path you do not know, use `phase_field.py`. For the load at which a given crack starts to grow, `fracture.py` is enough.

```python
import numpy as np
from fea_engine import DelaminationSpecimen

mat = dict(E11=122700., E33=10100., G13=5500., nu12=.25, nu13=.25, nu23=.45, G_Ic=0.969, G_IIc=1.719, sigma_c=80., tau_c=100.,
           width=25.4, arm_thickness=1.56, length=102., half_span=51.)        # AS4/PEEK; N, mm, MPa
s = DelaminationSpecimen("enf", mat, a0=39.3)
r = s.run(np.arange(0.5, 4.0, 0.1), stop_drop=0.97)
print(r["P"].max())                                                           # 654 N (measured: 734 N); under 1 minute
```

### How accurate is it?

| Check | Result |
|---|---|
| Interface law in a bar test, mode I and II | within 0.5% of the exact cohesive law |
| Bulk model against a second, separately written solver, 6 load cases | same peak load to 5 digits; load curves within 0.9% of the peak |
| Crack turning towards fibres against Griffith theory, 6 cases | kink angle 1 to 5 degrees low; load at the kink up to 25% high |
| DCB, ENF, MMB against fracture mechanics, `ell` = 0.33 mm | toughness from the load curve about 1% high (DCB, MMB) on the default mesh, 2 to 5% with 5 elements per `ell`; AT2 with a corrected band 30 to 39% low (DCB, ENF) |
| AS4/PEEK experiments, 5 tests, published inputs, nothing fitted | mean error in peak load 3.1% with linear softening, 7.3% with the default long-tail law |
| Carbon/epoxy fabric experiments, 12 tests | constant onset toughness: peaks 16 to 35% low; with a mode I toughness curve fitted to the DCB: DCB peak 12% low, MMB still 30 to 32% low |

<table>
<tr>
<td align="center"><a href="fea_engine/examples/delamination_validation/"><img src="fea_engine/examples/delamination_validation/as4_peek_validation.png" width="480"></a><br><sub><b>AS4/PEEK</b>: predicted load curves and measured peaks</sub></td>
<td align="center"><a href="fea_engine/examples/delamination_validation/"><img src="fea_engine/examples/delamination_validation/carbon_epoxy_validation.png" width="480"></a><br><sub><b>Carbon/epoxy fabric</b>: model against 12 measured curves</sub></td>
</tr>
</table>

Limits of the sharp-interface comparisons above: 2-D, small displacements; the crack stays on the given interface; sudden crack jumps are not modelled. The 3-D phase-field and 3-D cohesive modules are separate. Details: [User Guide](USER_GUIDE.md#s-17c), [validation example](fea_engine/examples/delamination_validation/README.md).

<a id="gallery"></a>

## 🖼️ Example gallery

All gallery examples of both packages, including the contact examples (`fea_03`, `fea_09`, `fea_10`, `fea_17`, `rom_07`) and the fracture examples (`fea_11`, `fea_12`). Each script prints its own validation numbers and saves its figure.

<table>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_01_cantilever_beam.py"><img src="fea_engine/examples/gallery/fea_01_cantilever_beam.png" width="330"></a><br><sub><b>Cantilever</b>: von Mises stress and mesh convergence to the beam-theory value</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_02_hyperelastic_neo_hookean.py"><img src="fea_engine/examples/gallery/fea_02_hyperelastic_neo_hookean.png" width="330"></a><br><sub><b>Neo-Hookean</b>: large-strain hyperelasticity, load-deflection against a linear reference</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_03_hertzian_contact.py"><img src="fea_engine/examples/gallery/fea_03_hertzian_contact.png" width="330"></a><br><sub><b>Penalty contact</b>: block pressed onto a rigid circular obstacle</sub></td>
</tr>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_04_plasticity_strip.py"><img src="fea_engine/examples/gallery/fea_04_plasticity_strip.png" width="330"></a><br><sub><b>J2 plasticity</b>: plastic strain localises at the hole of a plate</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_05_modal_analysis.py"><img src="fea_engine/examples/gallery/fea_05_modal_analysis.png" width="330"></a><br><sub><b>Modal analysis</b>: first four mode shapes of a cantilever</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_06_topology_optimization.py"><img src="fea_engine/examples/gallery/fea_06_topology_optimization.png" width="330"></a><br><sub><b>Topology optimisation</b>: 86.8 % less compliance at fixed volume</sub></td>
</tr>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_07_pyvista_visualization.py"><img src="fea_engine/examples/gallery/fea_07_pyvista_2d_von_mises.png" width="330"></a><br><sub><b>PyVista contour</b>: von Mises stress on the deformed cantilever (optional <code>viz</code> extra)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_08_pyvista_animation_sections_rom.py"><img src="fea_engine/examples/gallery/fea_08_rom_rank4.png" width="330"></a><br><sub><b>Full vs reduced</b>: POD rank 4, with the error field (optional <code>viz</code> extra)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_09_sparse_obstacle_contact.py"><img src="fea_engine/examples/gallery/fea_09_sparse_obstacle_contact.png" width="330"></a><br><sub><b>Sparse exact contact</b>: <code>Quad4Laplace</code> membrane on an obstacle, contact set, route timing (<code>fea_09</code>)</sub></td>
</tr>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_10_bdf2_contact_dynamics.py"><img src="fea_engine/examples/gallery/fea_10_bdf2_contact_dynamics.png" width="330"></a><br><sub><b>BDF2 contact dynamics</b>: order 2 against order 1, bar impact (<code>fea_10</code>)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_11_phase_field_crack_path.py"><img src="fea_engine/examples/gallery/fea_11_phase_field_crack_path.png" width="330"></a><br><sub><b>Phase-field crack path</b>: straight in tension, turning in shear, no path prescribed (<code>fea_11</code>)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_12_delamination.py"><img src="fea_engine/examples/gallery/fea_12_delamination.png" width="330"></a><br><sub><b>Delamination</b>: MMB test on AS4/PEEK; why the sharp-interface model gets the load right (<code>fea_12</code>)</sub></td>
</tr>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_13_homogenization.py"><img src="fea_engine/examples/gallery/fea_13_homogenization.png" width="330"></a><br><sub><b>Homogenization</b>: ply stiffness from fibre and epoxy, checked against published values (<code>fea_13</code>)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_14_viscoelastic_ply.py"><img src="fea_engine/examples/gallery/fea_14_viscoelastic_ply.png" width="330"></a><br><sub><b>Viscoelasticity</b>: creep of an epoxy bar and of a ply over 10 years (<code>fea_14</code>)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_15_viscoplasticity.py"><img src="fea_engine/examples/gallery/fea_15_viscoplasticity.png" width="330"></a><br><sub><b>Viscoplasticity</b>: cyclic loading, creeping cylinder, ply at three speeds (<code>fea_15</code>)</sub></td>
</tr>
<tr>
<td align="center"><a href="fea_engine/examples/gallery/fea_17_hertz_line_contact.py"><img src="fea_engine/examples/gallery/fea_17_hertz_line_contact.png" width="330"></a><br><sub><b>Hertz line contact</b>: exact Signorini vs Johnson cylinder and wedge (<code>fea_17</code>)</sub></td>
<td align="center"><a href="fea_engine/examples/gallery/fea_18_crack_3d.py"><img src="fea_engine/examples/gallery/fea_18_crack_3d.png" width="330"></a><br><sub><b>Crack in 3-D</b>: a corner crack grows through a square bar (<code>fea_18</code>)</sub></td>
</tr>
<tr>
<td align="center"><a href="rom_engine/examples/gallery/rom_01_pod_basis.py"><img src="rom_engine/examples/gallery/rom_01_pod_basis.png" width="330"></a><br><sub><b>POD basis</b>: singular-value decay and reconstruction error</sub></td>
<td align="center"><a href="rom_engine/examples/gallery/rom_02_galerkin_parametric_rom.py"><img src="rom_engine/examples/gallery/rom_02_galerkin_parametric_rom.png" width="330"></a><br><sub><b>Parametric Galerkin ROM</b>: affine parametric reduction</sub></td>
<td align="center"><a href="rom_engine/examples/gallery/rom_03_greedy_frequency_training.py"><img src="rom_engine/examples/gallery/rom_03_greedy_frequency_training.png" width="330"></a><br><sub><b>Greedy training</b>: adaptive against uniform frequency sampling</sub></td>
</tr>
<tr>
<td align="center"><a href="rom_engine/examples/gallery/rom_04_balanced_truncation.py"><img src="rom_engine/examples/gallery/rom_04_balanced_truncation.png" width="330"></a><br><sub><b>Balanced truncation</b>: actual error stays below the certified bound</sub></td>
<td align="center"><a href="rom_engine/examples/gallery/rom_05_nonlinear_modal_rom.py"><img src="rom_engine/examples/gallery/rom_05_nonlinear_modal_rom.png" width="330"></a><br><sub><b>Nonlinear modal ROM</b>: 2 modes vs 51-DOF full-order beam, max error 3.3 %</sub></td>
<td align="center"><a href="rom_engine/examples/gallery/rom_06_dataset_diagnostics_uq.py"><img src="rom_engine/examples/gallery/rom_06_dataset_diagnostics_uq.png" width="330"></a><br><sub><b>Dataset diagnostics and UQ</b>: coverage and ensemble uncertainty</sub></td>
</tr>
<tr>
<td align="center"><a href="rom_engine/examples/gallery/rom_07_contact_rom_dynamics.py"><img src="rom_engine/examples/gallery/rom_07_contact_rom_dynamics.png" width="330"></a><br><sub><b>Contact ROM</b>: reduced dynamics against full order, error against basis size, greedy against random snapshots (<code>rom_07</code>)</sub></td>
<td align="center"><a href="rom_engine/examples/gallery/rom_08_roh_phase_field.py"><img src="rom_engine/examples/gallery/rom_08_roh_phase_field.png" width="330"></a><br><sub><b>ROH-PFM</b>: matrix phase field on a fibre cell, ply softening (<code>rom_08</code>)</sub></td>
</tr>
</table>

Click an image to open the script that produced it. `fea_08` also writes two animated GIFs; `fea_07` and `fea_08` need the optional `pyvista` package. Gallery figures are in `examples/gallery/` of each package.

<a id="s-6"></a>

## 🧪 Examples

| Where | What |
|---|---|
| `fea_engine/examples/main.py` | Eight problems run end to end against closed-form references. |
| `fea_engine/examples/gallery/` | Cantilever beam, hyperelasticity, Hertzian contact, plasticity, modal analysis, topology optimisation (with a README). |
| `fea_engine/examples/` | Buckling, arc-length snap-through, 3-D frames, shells, higher-order elements, sparse vs dense timing, SciPy vs torch benchmark. |
| `fea_engine/examples/delamination_validation/` | DCB, ENF and MMB delamination predictions against two published experimental data sets (with a README). |
| `rom_engine/examples/gallery/` | POD basis, parametric Galerkin ROM, greedy frequency training, balanced truncation, nonlinear modal ROM, dataset diagnostics (with a README). |
| `rom_engine/examples/` | Two-region beam affine sweep, frequency sweep, certified bounds, mode-shape recovery, plate modal identification. |

Run an example from its package folder, for instance
`cd fea_engine && python examples/main.py`.

<a id="batched"></a>

## ⚡ Important note: batched nonlinear element kernels and vectorised assembly

> [!IMPORTANT]
> **Opt-in, off by default.** The nonlinear elements `Quad4PlaneStressTL`, `Hex8SolidTL`, `Hex20SolidTL`, `Tet10SolidTL` and the `Quad4Marguerre` shallow shell can evaluate force and tangent for all elements of a block at once, and `FESystem` can assemble them without a Python loop over elements, into a sparse tangent that a sparse Newton solve uses. The loop versions remain the default and the reference; every batched result is tested against them. Measured on the author's machine (12 CPUs): kernel force 102x (Quad4), 47x (Hex8), 23x (Hex20) and 41x (Tet10) faster than the loop, agreeing to 8.4e-15 relative or better. Those factors are element-kernel timings. A whole nonlinear solve also pays for assembly and the linear solver, so the end-to-end gain is smaller.

### Why it is needed

A nonlinear (total-Lagrangian) element has no precomputed matrix: its force and tangent depend on the current displacement, so they are recomputed in every Newton iteration. Per element and Gauss point the work is

```
F = I + (dN/dX)ᵀ u_e          deformation gradient
E = ½ (FᵀF − I)               Green-Lagrange strain
S = D : E                     second Piola-Kirchhoff stress (Saint Venant-Kirchhoff)
f_e = Σ_g w_g J0_g  B(u_e)ᵀ S           internal force
K_e = Σ_g w_g J0_g [ B(u_e)ᵀ D B(u_e) + geometric term(S) ]     tangent
```

The package's loop does this one element at a time in Python, and for small elements the interpreter, not the arithmetic, is the cost: the element is a few hundred flops wrapped in thousands of Python operations. The same is true of the scatter `K[np.ix_(g, g)] += K_e` into a dense `n × n` array, and of the dense `np.linalg.solve` that follows.

### Theory: batch over elements, fold over Gauss points

All elements of a block share the same shape-function derivatives per Gauss point in the reference configuration. The batched kernel therefore stacks the data as arrays with a leading element axis, coordinates `(E, n_nodes, dim)` and displacements `(E, ndof)`, and replaces the element loop by array contractions (einsum or batched matrix products) over axes `(E, G)`. It returns `(E, ndof)` forces and `(E, ndof, ndof)` tangents in the same local DOF order as the loop. Three ideas carry the speed-up and the scalability:

- **No interpreter per element.** The element loop becomes one NumPy call per kernel stage. This is the dominant gain for 2-D elements, where the arithmetic per element is tiny.
- **Folding the Gauss-point sum.** `K_e = Σ_g w_g Bᵍᵀ D Bᵍ` is evaluated as a single product with contraction length `G × 6` (the weights are folded into `D B`), instead of `G` small products. This was about 1.9x to 2.0x faster than the plain per-Gauss-point form on the 3-D hexahedron kernel, in the plan's measurement.
- **A cached geometry and a cached sparsity pattern.** The reference gradients `dN/dX` and `det(J0) w` come from `MeshTransformation` once per block. The CSR pattern of the assembled tangent and, for every entry of every element matrix, its position in the CSR data array are computed once (one `np.unique` over the flattened row/column keys). Each later tangent assembly is `bincount(positions, weights=K_e)`: no sorting, no COO-to-CSR conversion and no `n × n` array.

### Implementation

| Piece | Where | What it does |
|---|---|---|
| Batch protocol | `batched_kernels.py`; `Element.supports_batch` | An element opts in with `supports_batch = True` and `internal_force_batch` / `tangent_stiffness_batch`; a formulation without them is assembled by the loop, block by block, with the reason recorded in `FESystem.last_assembly_modes` |
| Chunking | `batched_kernels.chunk_slices` | A block is split so the estimated working memory stays under a budget (256 MB default) or under `chunk_size`; a Hex20 3x3x3 strain-displacement array alone is 78 kB per element, so an unchunked 10⁵-element block would need gigabytes. Chunked and unchunked results agree to summation order, not bit for bit |
| Elements | `elements/nonlinear_solids.py`, `elements/hex_tl.py`, `elements/shells_marguerre.py` | Batched `Quad4PlaneStressTL` and `Tet10SolidTL`; new total-Lagrangian `Hex8SolidTL` and `Hex20SolidTL`, each written twice (a plain per-Gauss-point reference and the batched kernel) so the two can check each other; batched `Quad4Marguerre` shallow shell, whose kernels compute their own geometry (`batch_uses_geometry = False`, so `FESystem` passes only the DOF map) |
| Assembly | `FESystem.assemble_internal_force` / `assemble_tangent_stiffness` | New keywords `vectorized`, `chunk_size`, `sparse`; `FESystem.batch_support_report()` says which blocks can be batched. Defaults reproduce the previous behaviour |
| Sparse Newton | `nonlinear_solver.py`, `NewtonOptions` | `sparse_tangent`, `lu_ordering` and `reuse_factorization` fields; sparse LU factorisation instead of a dense solve in the static, displacement-control, arc-length and transient drivers |
| Contact | `contact_batch.py`; `FESystem.add_contact_set` | `ContactSet2D` / `ContactSet3D`: penalty contact of many slave-master pairs in one call, with a KD-tree candidate search |
| Hyper-reduction | `FESystem.element_forces` / `element_tangents`; `rom_engine` `ECSW.fit_batched`, `ecsw_training_matrix_batched`, `nonlinearity_indicator_batched` | Element-level hooks, so ECSW training and the domain-partition indicator run without a Python loop over elements and snapshots |
| Constraints and torch | `FESystem.eliminate_constraints`; `batched_kernels_torch.py` | Elimination of homogeneous constraints; a torch version of the same kernels (CPU or CUDA) |
| Epoxy laws with gradients | `polymer_laws_torch.py` | Fits the epoxy and cracking laws to tests, with exact derivatives from torch (optional) |

```python
fes.batch_support_report()                                   # which blocks can be batched, and why not
f = fes.assemble_internal_force(u, mat, vectorized=True)
K = fes.assemble_tangent_stiffness(u, mat, vectorized=True, sparse=True)   # scipy CSR
opts = NewtonOptions(sparse_tangent=True)                    # sparse Newton in the nonlinear drivers
```

### Measured advantages

Times from `paper/results/batched_kernels.json` (12 CPUs, NumPy 1.26.4, SciPy 1.15.3, Windows); the reference route is timed once, the batched route is the minimum of five runs; agreement is the maximum relative difference to the loop.

| Case | Elements / DOFs | Force | Tangent | Whole-system force | Sparse LU against dense solve | Agreement |
|---|---|---|---|---|---|---|
| `Quad4PlaneStressTL` | 1,600 / 3,362 | 102x | 64x | 112x | 12.7x | 8.4e-15 |
| `Hex8SolidTL` | 1,536 / 6,075 | 47x | 35x | 51x | 3.3x | 4.1e-15 |
| `Hex20SolidTL` | 432 / 6,951 | 23x | 17x | 22x | dense not run | 7.1e-15 |
| `Tet10SolidTL` | 768 / 4,131 | 41x | 53x | 28x | 1.8x | 4.2e-15 |

| Other batched paths | Measured |
|---|---|
| Contact search, KD-tree against loop | 89x (2-D, 200 pairs), 151x (3-D, 1,152 pairs); same pairs found |
| Contact force / tangent, set against per pair | 51x / 49x (2-D), 106x / 80x (3-D) |
| Hyper-reduction on 400 elements, 8 snapshots | training matrix 92x, reduced force 11x, nonlinearity indicator 76x; the same 13 elements selected by ECSW |
| Constraint elimination | 3% overhead on tangent and force assembly |
| Torch kernels, 1,536 Hex8 | CPU 3.3x (force) and 2.5x (tangent) over NumPy; CUDA 2.9x and 1.1x. The GTX 1050 was no faster than torch on the CPU for the one case timed |

### Limits and cautions

- **The gain depends on the element.** For a 2-D element the saving is mostly interpreter overhead, so the factor is large. A 3-D hexahedron is compute-bound: in the plan's measurement a batch-of-one call of the same kernel was only about 1.1x slower (tangent) than the batched one, so most of the 3-D gain over the loop comes from the folded kernel, the sparse tangent and the cheaper solve, not from removing the loop. At around 11,000 DOFs the sparse solve, not the assembly, dominates.
- **Single runs on one machine.** The figures show direction and order of magnitude, not precise ratios; the reference route was timed once.
- **Opt-in.** Nothing changes unless you ask. Path-dependent elements (those that need `state` or `iter_state`) are not batched.
- **Sparse ordering and factorisation reuse are not free wins.** The SuperLU symmetric-mode ordering did not help on a generic Hex20 mesh, and reusing the factorisation (modified Newton) can need more iterations; both are opt-in settings with full Newton as the default.
- **Not tested:** meshes of 10⁵ elements, batched friction, updating contact pairs during a solve. The batched `ContactSet` evaluates penalty contact only, with a smoothed penalty law available through `smoothing_length` (default 0 is the package law).
- `rom_engine` does not import `fea_engine`: its batched hooks take plain callables, `fn(elements, U_local)`.

Plan, research, per-item notes and every number above: [`fea_engine/docs/batched_nonlinear_kernels_plan.md`](fea_engine/docs/batched_nonlinear_kernels_plan.md); benchmark script: `paper/experiments/e10_batched_kernels.py`.

<a id="s-5"></a>

## 🖥️ CPU, multi-core and GPU

```python
sys = FESystem(mesh, elem, thickness=0.02, backend="torch", device="cuda")   # GPU solve
```

SciPy is the default and torch/CUDA are opt-in. Neither package schedules its
own threads; multi-core use comes from the BLAS library NumPy links against.

- **CPU threads:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` before NumPy is imported.
- **`run.py`:** runs any script with a chosen core count without editing it (see the docstring at the top of `run.py`).
- **GPU:** only pays off for large sparse systems; small models are usually faster on the CPU. `backend="auto"` chooses for you above 5000 free DOF.
- **Sweeps:** the frequency/amplitude sweeps in `rom_engine.attractor` accept `n_jobs=` for multi-process execution.

Details, measured examples and a "when does a GPU help" table are in the
"Multi-core, CPU and GPU (PyTorch) usage" section of `USER_GUIDE.md`.

<a id="s-7"></a>

## 📚 Documentation

| File | Contents |
|---|---|
| [docs/index.md](docs/index.md) | Map of the published documents, and which file to open for each kind of reader. |
| [README.md](README.md) | Overview, install, quick start, examples, tests, and license. |
| [USER_GUIDE.md](USER_GUIDE.md) | Getting started, concepts, a tour of every capability with worked examples, multi-core and GPU usage, performance numbers. |
| [USER_GUIDE.html](https://abhi2k16.github.io/fea-rom-computation-suite/USER_GUIDE.html) | The same user guide as a page. |
| [API_REFERENCE.md](API_REFERENCE.md) | Every public class, function and method with signature and purpose, a task-to-API map, and eight executed examples. |
| [API_REFERENCE.html](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html) | The same reference as a page. Script names and API names open the matching source on GitHub. |
| [CHANGELOG.md](CHANGELOG.md) | What changed, with measured results and corrections. |
| [fea_engine/README.md](fea_engine/README.md), [rom_engine/README.md](rom_engine/README.md) | Full module references and validation records. |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to install for development, run the tests, and report a change. |
| [SECURITY.md](SECURITY.md) | How to report a problem in the code. |
| [CITATION.cff](CITATION.cff) | How to cite this software. |
| [LICENSE](LICENSE) | MIT License for the code. |
| Example folders | Each example folder has its own README. |

<a id="s-8"></a>

## 🗂️ Repository layout

```text
computation-suite/
  fea_engine/            finite element package   (src/, tests/, examples/, docs/)
  rom_engine/            reduced-order modeling   (src/, tests/, examples/, docs/)
  docs/                  documentation index and architecture figure
  run.py                 run any script with a chosen number of CPU cores
  README.md
  USER_GUIDE.md
  API_REFERENCE.md
  API_REFERENCE.html
  CHANGELOG.md
  CONTRIBUTING.md
  SECURITY.md
  CITATION.cff
  LICENSE
  module_review_*.md
  *_Technical_Notes.*
```

Both packages use the standard `src/` layout and are pip-installable.

<a id="s-9"></a>

## ✅ Tests

```
cd fea_engine  && pytest tests/ -q
cd rom_engine  && pytest tests/ -q
```

Last full run (2026-12-26, Linux, 4 processes, without PyTorch): `fea_engine` 1,903 passed, 123 skipped, 2 expected failures; `rom_engine` 721 passed, 62 skipped.
No test failed. `fea_engine` took about 17 minutes, `rom_engine` just over one (`pytest -n 4` needs `pytest-xdist`).

Tests that need PyTorch or another optional package skip themselves when it is not installed. The test
suites compare against analytic solutions, independent implementations and
theorems (for example passivity and certified bounds); `rom_engine/docs/testing_methodology.md`
describes the approach.

<a id="s-10"></a>

## ⚠️ Notes and limits

- **Units:** the packages are unit-agnostic. Use one consistent system, such as SI.
- **Reduced results:** always compare a reduced result with at least one full-order solve before relying on it.
- **Torch coverage is selective:** `backend="torch"` currently affects `solve_static()` and a few named routines; modal, buckling and the explicit transient drivers stay SciPy/NumPy-only.
- **Research-grade modules** in `rom_engine` (neural operator, latent ODE, reduced-basis operator, ensemble UQ, differentiable correction) are prototypes.
- **Gmsh:** Gmsh-based geometry support has been removed; use the structured mesh generators, `meshio`, or mesh files from external tools.

<a id="s-11"></a>

## 📄 License

MIT License, Copyright (c) 2026 Abhijeet. The full text is in [`LICENSE`](LICENSE) here and in
[`fea_engine/LICENSE`](fea_engine/LICENSE) and [`rom_engine/LICENSE`](rom_engine/LICENSE); both packages declare `MIT` in their
`pyproject.toml` and ship the file (`license-files = ["LICENSE"]`).

The MIT License covers the code only, including the scripts in `packages_book`. The book (text, figures and tables in `packages_book`
and in the [online version](https://abhi2k16.github.io/fea-rom-computation-suite/)) is copyright (c) 2026 Abhijeet Kumar, all rights
reserved; see [`LICENSE-BOOK.txt`](packages_book/LICENSE-BOOK.txt) and the copyright page of the book.
