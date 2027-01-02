<div align="center">

# computation-suite user guide: `fea_engine` and `rom_engine`

**Getting started, concepts, worked examples, multi-core and GPU usage, performance**

![fea_engine](https://img.shields.io/badge/fea__engine-1.2.0-2563eb?style=for-the-badge)
![rom_engine](https://img.shields.io/badge/rom__engine-0.4.0-7c3aed?style=for-the-badge)
![python](https://img.shields.io/badge/python-3.9+-3776ab?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-1.22+-013243?style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-1.8+-0054a6?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-optional-ee4c2c?style=for-the-badge)
![license](https://img.shields.io/badge/license-MIT-16a34a?style=for-the-badge)

</div>

## 🧭 Contents

| | |
|---|---|
| 🧭 [Reader path](#s-0) | 🚀 [Get Started](#s-2) |
| 💡 [Concepts](#s-6) | 📘 [API Reference](#s-32) |
| 📖 [User Guide](#s-11) | ⚡ [Multi-core, CPU and GPU (PyTorch) usage](#s-35) |
| 🖼️ [Example Gallery](#s-26) | 📈 [Performance](#s-42) |
| 🔬 [Advanced capabilities (research-grade)](#s-29) | 🧭 [Where to go deeper](#s-43) |

A first finite-element model and a first reduced model are in Get Started. Meshes, elements, solvers, contact and the ROM workflows are in the User Guide. Phase-field fracture, cohesive interfaces, hyper-reduction and the research-grade modules are later chapters. The capability table in Solvers is the place to check which solves can use PyTorch.

<a id="s-0"></a>

## Reader path

| If you want to… | Start here |
|---|---|
| Build and solve a first linear model | [Quickstart](#s-4), then [Meshes](#s-12), [Elements](#s-13) and [Solvers](#s-15) |
| Run nonlinear, contact or fracture analyses | [Nonlinear analysis](#s-17), [Unilateral contact](#s-17a), then the phase-field and delamination chapters |
| Reduce a model, linear or nonlinear | [ROM: linear workflow](#s-20), then the later ROM chapters |
| Use several cores, PyTorch or a GPU | [Differentiability and GPU backends](#s-19) and [Multi-core, CPU and GPU](#s-35) |
| Read material models and laminate fracture | The chapters from [Viscoelasticity](#s-17f) through [Ply cracks that start a delamination](#s-17l) |

Units: most finite-element examples use SI units (metres, newtons, pascals). Phase-field delamination and the 3-D crack examples use millimetres and kilonewtons, or newtons, millimetres and megapascals where the section says so. The bonded-cell examples use micrometres, megapascals and seconds. A worked example that sets physical numbers starts with a units comment. The packages do not convert units.

---


A fast, from-scratch, NumPy/SciPy-native finite element and reduced-order
modeling toolkit — with an entirely optional PyTorch layer for GPU
acceleration and automatic differentiation. Everything below was run
against the actual packages in this repository while writing this guide,
not written from memory — every number quoted (deflections, frequencies,
speedups, error percentages) came out of a real Python session, not an
illustrative estimate. Structured the way a documentation site would lay
it out: Get Started, Concepts, User Guide, Example Gallery, API
Reference, Multi-core/CPU/GPU usage, Performance, and pointers for going deeper.
On the rendered page, each script name outside a code listing opens that file on GitHub.

<a id="s-1"></a>

## 💪 Core strengths

- **Two packages, one clean boundary.** `fea_engine` is a full-order
  finite element solver (statics, dynamics, linear and nonlinear
  mechanics). `rom_engine` is a reduced-order-modeling toolkit that
  compresses and accelerates it. `rom_engine`'s library code never
  imports `fea_engine` — every reduction routine takes plain NumPy
  arrays or a plain Python callable, so it works equally well against
  matrices from any other FE source.
- **NumPy/SciPy core, PyTorch opt-in.** A bare `import fea_engine` or
  `import rom_engine` never requires `torch` or `matplotlib`. Every GPU/autograd-capable
  code path is a `backend="torch"` (or
  `method="autograd"`) switch layered on top of an already-complete
  NumPy/SciPy implementation — choosing torch never removes or hides
  the default path.
- **Comprehensive element and analysis coverage.** Truss, beam, plate,
  shell, and 3-D solid elements (linear and quadratic); static, modal,
  transient (implicit/explicit), harmonic, and random-vibration solves;
  geometric/material/contact nonlinearity with four different nonlinear
  drivers (monotonic, displacement-control, arc-length, transient).
- **Results you can read by name.** Solutions are `FEField` arrays that
  know their DOFs, nodes, units and mesh: `U.component("uy", nodes="tip")`
  instead of `U[2*i+1]`, plus `stress`, `von_mises` and `reactions` as
  fields of the same kind, `FieldSeries` for load paths and time histories,
  one-line plots, and ParaView export. Plain NumPy indexing still works.
- **Boundary conditions beyond "fixed".** Named DOFs and node sets, springs,
  Winkler/Robin elastic foundations, general linear constraints and periodic
  ties, and material, density or thickness that vary in space.
- **Checked against theory.** An independent benchmark suite (patch tests on
  all eight continuum elements, exact pure-bending, observed convergence
  orders, vibration and large-deflection references) plus a small
  `convergence` module for your own mesh studies.
- **A genuinely broad reduced-order-modeling toolbox.** Linear
  intrusive projection (POD/Galerkin/affine/frequency), classical
  systems-and-control MOR (Krylov, balanced truncation), non-intrusive
  identification straight from frequency-response data (no matrices
  needed), and nonlinear surrogate ROMs (RBF, polynomial, and neural
  network), all sharing one offline/online design.
- **Debugging-friendly, not a black box.** No JIT, no form compiler, no
  DSL — everything is plain, inspectable Python built on `numpy`/`scipy`
  arrays, with a small, explicit set of opt-in switches (`backend=`,
  `device=`, `method=`) for the parts that reach for `torch`.

---

<a id="s-2"></a>

# 🚀 Get Started

<a id="s-3"></a>

## ⚙️ Installation

```bash
cd fea_engine
pip install -e .                 # core: numpy>=1.22, scipy>=1.8 only
pip install -e ".[plot]"         # + matplotlib, for mesh.py's plot_*
pip install -e ".[viz]"          # + pyvista and imageio: 3-D plots, animations (GIF), slices, ROM comparison
pip install -e ".[dev]"          # + pytest/pytest-cov, to run the test suite
```

> [!NOTE]
> Gmsh meshing is not part of `fea_engine`. Structured meshes come from `mesh.py`. Mesh files, including a Gmsh `.msh` file, are read by `mesh_io.py`. 3-D plots use `visualization/pyvista_plot.py` after `pip install -e ".[viz]"`.

```bash
cd rom_engine
pip install -e .                 # core: numpy, scipy only
pip install -e ".[fea]"          # + fea_engine, needed to run tests/examples (not the library itself)
pip install -e ".[dev]"          # + pytest, to run the test suite
```

`matplotlib` is **not** imported by `fea_engine/__init__.py` — a plain
`import fea_engine` never requires it; it's pulled in explicitly only
when you call a `plot_*` function, so the core package stays light.
The same is true of `torch` (see "Differentiability & GPU Backends" below) — it
has no generic `[torch]` extra on purpose, because the right wheel
depends on your hardware:

```bash
# CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU (CUDA 12.6 build shown -- match this to your driver/GPU):
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

PyTorch installation, a successful import, CPU execution, and GPU execution are separate checks. A bare `pip install torch` may install a CUDA build. That build can still import on a machine with no NVIDIA GPU; `torch.cuda.is_available()` is then `False`, and `device="cuda"` will not run. Use the CPU index above when you want the CPU wheel. A CUDA build fails to import only when its CUDA runtime libraries cannot be loaded. GPU execution also needs a driver that matches the CUDA build, and a GPU whose compute capability that build still supports.

PyTorch 2.8.0+ CUDA builds dropped Maxwell/Pascal GPUs (compute capability 5.0/6.0, for example the GTX 9-series and 10-series). A Pascal card needs PyTorch 2.7.x with a matching `cuXXX` build; 2.7.0/`cu126` is the last line confirmed here to still support Pascal. With PyTorch 2.7.0+cu126, the import succeeded, `torch.cuda.is_available()` was true, and a static solve on an NVIDIA GeForce GTX 1050 agreed with the SciPy solve.

On Windows with an Anaconda/MKL install, NumPy and a pip-installed PyTorch can each load an OpenMP runtime and the process may abort with `OMP: Error #15`. `KMP_DUPLICATE_LIB_OK=TRUE` lets the process continue with two OpenMP runtimes loaded. It is a workaround for that duplicate-runtime abort, not a fix for wrong numerical results, and it can hide the underlying conflict. A fresh environment with one OpenMP runtime is the cleaner setup.

<a id="s-4"></a>

## ⚡ Quickstart

Every `fea_engine` problem is the same four objects, wired together:

| Object | Module | Role |
|---|---|---|
| `Material` / `Section` / a `D_xxx(mat)` constitutive matrix | `material.py` | What the structure is made of |
| `Mesh` (or `MultiBlockMesh`) | `mesh.py` / `geometry.py` | Where the nodes and elements are |
| An `Element` subclass instance (e.g. `Quad4PlaneStress()`) | `elements/` | How one element converts displacement to force |
| `FESystem` | `solver.py` | Assembles `K`/`M`/`C`/`F`, applies loads/BCs, solves |

```python
# Units: SI (m, N, Pa)
import numpy as np
from fea_engine import Material, D_plane_stress, Quad4PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh

mat = Material(E=2.1e11, nu=0.3, rho=7850.0)          # steel, SI units
mesh = rectangle_mesh(Lx=0.4, Ly=0.2, nx=24, ny=12)     # 0.4 x 0.2 m plate, 24x12 elements
elem = Quad4PlaneStress()
sys = FESystem(mesh, elem, thickness=0.02)               # 20 mm thick

sys.assemble_stiffness(D_plane_stress(mat), thickness=0.02)

tip = mesh.nodes_on_line(axis=0, value=0.4)               # nodes at x = 0.4 (the free edge)
sys.add_nodal_force(tip, dof_index=1, total_force=-20000.0)   # 20 kN downward, split across those nodes
sys.fix_dofs(mesh.nodes_on_line(axis=0, value=0.0), [0, 1])   # clamp x = 0 edge (both DOFs)

U = sys.solve_static()
```

Run exactly as written above, this produces a 325-node / 650-DOF model
with a mean tip deflection of **`U_y ≈ -1.797e-4 m`** (max
`|U| ≈ 1.814e-4 m`) — confirmed by running it, not estimated.

That five-step pattern — material → mesh → element → `FESystem` →
assemble/load/BC/solve — is the whole package. Everything else is a
variation on it: a different mesh generator, a different element, a
different `solve_*` call.

> [!TIP]
> **Shortcut for the common cases:** `geometry.py` collapses the
> mesh+element+`FESystem` setup into one call:

```python
from fea_engine.geometry import build_system
sys, mesh, elem = build_system(dim=2, Lx=0.4, Ly=0.2, nx=24, ny=12)   # plane_stress rectangle, by default
```

`dim` picks 1-D/2-D/3-D; `shape=` and `physics=` pick a different
default geometry/element on that dimension (e.g. `dim=2, physics='plate'`
for a Mindlin plate on the same rectangle, or `dim=1, physics='truss'`
for a truss instead of a beam on the same line). Unknown combinations
raise a `ValueError` listing what's actually registered.

**And for `rom_engine`**, the pattern in every example is always: build
`K`/`M`/`F` with `fea_engine`, then hand those plain arrays to
`rom_engine`.

```python
from rom_engine import PodBasis, GalerkinROM

# snapshot_matrix has one full-order solution per column.
# The runnable loop that builds it is in "ROM: linear workflow".
basis = PodBasis().fit(snapshot_matrix, n_modes=6, M=sys.M)   # mass-weighted
rom = GalerkinROM(basis).reduce_system(sys.K, M=sys.M, F=sys.F)
x_full, q_reduced = rom.solve_static()
```

This snippet is the reduction step only. `snapshot_matrix` is not created here. The worked example, including the snapshot loop and the measured error, is in "ROM: linear workflow".

<a id="s-5"></a>

## ✅ Verify Install

```bash
python -c "import fea_engine; print(fea_engine.__version__)"
python examples/main.py     # runs 8 problems end to end against closed-form references
```

```bash
python -c "import rom_engine; print(rom_engine.__version__)"
pip install -e ".[fea,dev]" && pytest tests/ -q      # 822 tests collected; validated against real fea_engine models
```

To run a package's full test suite, from inside its folder (`pytest-xdist` runs the tests in parallel and
is optional; drop `-n auto` without it):

```bash
pip install pytest-xdist
cd fea_engine && python -m pytest tests -q -rs -n auto     # 2072 tests collected
cd ../rom_engine && python -m pytest tests -q -rs -n auto  # 822 tests collected
```

A few tests skip when an optional dependency is missing (for example `meshio`); `-rs` lists them with the reason.

The PyVista visualization tests (`tests/test_pyvista_plot.py`, `test_pyvista_animation.py`, `test_pyvista_sections.py`,
`test_pyvista_comparison.py`, `test_pyvista_model.py`) need `pip install -e ".[viz]"` and skip without PyVista. The ones that render a
picture also skip when there is no display for VTK; on a headless Linux machine run them as
`xvfb-run -a python -m pytest tests/test_pyvista_*.py -q -rs`. On a Windows desktop with the extra installed the
suite passed, and gallery scripts 7, 8 and 16 reproduce the numbers quoted in `fea_README.md`.

Minimal install + smoke test for both packages together:

```bash
cd fea_engine  && pip install -e ".[plot,dev]"
cd ../rom_engine && pip install -e ".[fea,dev]"

python -c "import fea_engine, rom_engine; print(fea_engine.__version__, rom_engine.__version__)"
cd ../fea_engine && python examples/main.py
cd ../rom_engine && python examples/two_region_beam_rom.py
```

---

<a id="s-6"></a>

# 💡 Concepts

<a id="s-7"></a>

## `fea_engine`: what it is, and when to reach for it

`fea_engine` is a pure-Python (NumPy/SciPy) finite element package. It
covers:

- **Statics**: linear elastic, and geometrically/materially/contact
  nonlinear.
- **Dynamics**: implicit and explicit time integration, modal
  superposition, harmonic (frequency) response, random vibration (PSD).
- **Elements**: truss, 2-D beam (linear and large-rotation
  corotational), 3-D beam/frame, plane stress/strain (linear and
  quadratic), Mindlin plate, MITC4 shell, 3-D solid brick/tet (linear
  and quadratic), contact/gap elements.
- **Geometry**: a zero-dependency structured-mesh path (rectangles,
  boxes, mapped holes). Mesh files from other programs are read by `mesh_io.py`.

The whole package is organized around one rule: every axis of variation
— a new material, a new element, a new geometry, a new load type, a new
solve strategy — lives behind a registry entry or a subclass, so
`solver.py` never has to know whether it's solving a truss or a 3-D
solid. That's also why it's a good base for `rom_engine` to sit on top
of: `FESystem` always exposes the same `K`, `M`, `C`, `F`
matrices/vectors regardless of the physics underneath.

<a id="s-8"></a>

## `rom_engine`: what it is, and the one design decision that matters most

`rom_engine` compresses and accelerates full-order structural models.
Its core modules (`pod.py`, `galerkin.py`, `affine.py`, `frequency.py`)
take **plain NumPy arrays** — `K`, `M`, `C`, `F`, snapshot matrices — not
`fea_engine` objects. `rom_engine`'s library code never imports
`fea_engine`. That decoupling is deliberate: `rom_engine` works with
matrices from any FE source, and `fea_engine` is simply the most
convenient way to *get* those matrices in this repository (it's the
package used to build every validation fixture and example in
`rom_engine`'s own test suite). The same routines accept `K`, `M`, `C` and `F` from another finite-element program.

| You need to... | Use |
|---|---|
| Build a mesh, assemble a model, and solve it | `fea_engine` |
| Run a modal, transient, contact, or fracture analysis | `fea_engine` |
| Generate snapshot columns | `fea_engine`, or any other solver that returns arrays |
| Build a POD, Krylov, or balanced-truncation basis | `rom_engine` |
| Project a model and solve the reduced system | `rom_engine` |
| Compare a reduced prediction with the full-order solution | both, or `rom_engine` plus the full-order arrays |

Notation used later: `K`, `M`, `C` and `F` are the stiffness, mass, damping and force arrays; `U` is the full-order displacement; `V` is the reduced basis; `q` is the reduced coordinate vector; `n` is the full-order size and `r` is the reduced size. In Python these are ordinary arrays such as `sys.K`, `basis.V` and `q_reduced`.

A check against a closed-form frequency or a second discretisation is code verification. A mesh study that shows the discretisation error falling is solution verification. Agreement with a measured structural test would be validation. A single worked example shows that a route runs; it is not, by itself, a validation of the package.

<a id="s-9"></a>

## 🔀 The offline/online split

Every reduction technique in `rom_engine` is organized around the same
idea: do the expensive work (a handful of full-order solves, building a
reduced basis, projecting the full-order matrices onto it) **once,
offline**; then answer every subsequent query — a new load, a new
frequency, a new parameter value — **cheaply, online**, using only the
small reduced system, never touching the full-order model again. The
online sweep measured in "ROM: linear workflow" is what that
split buys after the offline basis has already been built.

<a id="s-10"></a>

## 🔥 The torch switch: NumPy-core, PyTorch-optional

Both packages treat `torch` as strictly opt-in. The rule that shows up
everywhere it's used: any function that needs only ordinary linear
algebra is written once and works identically with or without torch
installed; only the specific pieces that need GPU dispatch or automatic
differentiation are placed behind a `backend=`/`method=`/`device=`
argument, and calling one of those without torch installed raises a
clear error immediately (usually at construction, before any expensive
work has been done), rather than a confusing failure mid-computation.
Both packages check for torch with a broad `except Exception` at import
time, not the narrower `except ImportError` you might expect — a
GPU-linked build of torch that doesn't match the local driver can fail
partway through import with a different kind of error entirely, so the
check is written to catch any way the import can go wrong.

The switch appears in `FESystem`'s `backend="torch"` static solve, in element `method="autograd"` tangents, in the transient Newton solve, in selected `rom_engine` dense solves, in `NeuralSurrogate`, and in the differentiable-correction layer. The capability table in Solvers says which of those operations actually change.

---

<a id="s-11"></a>

# 📖 User Guide

<a id="s-12"></a>

## 🕸️ Meshes: two front ends, one contract

Every generator returns a `Mesh(nodes, elements, dim)` (or
`MultiBlockMesh` if more than one element topology is present) — plain
NumPy arrays. `FESystem`, `solve_static()`, `mesh.check_quality()`, all
of it, work identically no matter which front end produced the mesh.

**`mesh.py` — zero-dependency, structured/mapped:**

```python
from fea_engine.mesh import line_mesh, rectangle_mesh, box_mesh, rectangle_with_hole_mesh_quarter

m1 = line_mesh(L=1.0, n=20)                          # 1-D, for beams
m2 = rectangle_mesh(Lx=0.4, Ly=0.2, nx=24, ny=12)     # 2-D quad4 rectangle
m3 = box_mesh(Lx=1.0, Ly=0.1, Lz=0.1, nx=20, ny=4, nz=4)   # 3-D hex8 block
m4 = rectangle_with_hole_mesh_quarter(a=2.0, b=1.0, R=0.3, nr=8, ntheta=12)  # mapped hole approximation
```

**`mesh_io.py` — meshes made in other programs:**

`read_mesh(path, dim)` returns a `Mesh`, or a `MultiBlockMesh` if the file mixes shapes. `dim` is the dimension of the elements to keep.

| File | Read by | Named groups |
|---|---|---|
| Abaqus `.inp`, with parts, instances and `*INCLUDE` | own reader, nothing to install | node sets, element sets |
| Gmsh `.msh`, text format 2.2 or 4.1 | own reader | physical groups |
| Ansys `.cdb` (from `CDWRITE`) | own reader | components, `material_<n>` |
| Nastran, VTK/VTU, UNV, MED, binary Gmsh, ... | optional: `pip install fea_engine[meshio]` | if `meshio` provides them |

```python
from fea_engine.mesh_io import read_mesh

mesh = read_mesh("cell.inp", dim=2)
print(list(mesh.node_sets), list(mesh.element_sets))
phase = mesh.element_phase(["EPOXY", "FIBRE"])      # 0 or 1 for every element, for UnitCell, BondedCell, ViscoplasticStructure
system.fix_dofs("ROOT", ["ux", "uy"])                # node sets can be used by name
mesh.check_angles()                                  # smallest corner angle, 2-D
```

- **Groups on edges or faces** become node sets, ready for loads and supports.
- **Several instances:** sets are called `INSTANCE.SET`; every instance is an element set too.
- **Warnings** name the elements that were left out (wedges, pyramids, 27-node bricks) and sets that ended up empty.
- **Not read:** materials, sections, surfaces, boundary conditions and loads. `*NGEN`, `*ELGEN` and similar commands raise an error: export the finished mesh instead.
- **CAD geometry** (STEP/IGES) cannot be read: mesh it elsewhere and import the mesh.
- **Writing** (`write_mesh`) needs `meshio`; `fea_engine.export.write_vtu` writes results for ParaView without it.

A complete example, runnable as
`python fea_engine/examples/import_abaqus_mesh_demo.py` (or with your own
file: `python ... model.inp`), writes an Abaqus file by hand, reads it,
checks it, solves a cantilever and writes a `.vtu`:

```python
# Units: SI (m, N, Pa)
from fea_engine import mesh_io
from fea_engine.material import Material, D_solid3d
from fea_engine.elements import Hex8Solid3D
from fea_engine.solver import FESystem
from fea_engine.export import write_vtu

mesh = mesh_io.read_mesh("beam.inp", dim=3)          # nodes, elements and named sets
assert mesh.check_quality(Hex8Solid3D())              # all Jacobians positive: node order/orientation usable
s = FESystem(mesh, Hex8Solid3D())                     # the element formulation is chosen here, not read from the file
s.assemble_stiffness(D_solid3d(Material(E=2.1e11, nu=0.3, rho=7850.0)))
root = "ROOT"                                         # a node set of the file
tip = mesh.select_nodes(x=mesh.nodes[:, 0].max(), name="tip")
s.fix_dofs(root, [0, 1, 2])
s.add_nodal_force(tip, dof_index=2, total_force=-1000.0)
U = s.solve_static()
write_vtu("beam.vtu", fields={"displacement": s.field(U, "displacement")},
          point_data={"von_mises": s.von_mises(U)})   # open in ParaView
```

Measured (10 m x 1 m x 1 m cantilever, 20x2x2 `Hex8Solid3D`, 1 kN tip
load, steel): tip deflection 1.6682e-05 m, identical to the same beam built
with `box_mesh` to 7e-12 (relative); the ratio to Euler-Bernoulli is 0.876,
the usual bending stiffening of an 8-node hexahedron with two elements
through the depth, not an import error. Before trusting an imported mesh:
run `check_quality` with the element you will use (a different node order
gives negative Jacobians), compare the element count with the other
program's, keep one consistent unit system (units are not read), and check
quadratic elements from formats other than Abaqus, Gmsh, Ansys or VTU with a
patch test first (only those were verified).

<a id="s-13"></a>

## 🧱 Elements and quadrature: choosing an element

| Element | Module | Dim | DOF/node | Use for |
|---|---|---|---|---|
| `TrussTL2D`, `TrussPlastic2D` | `elements.trusses` | 1-D→2-D | 2 | Axial-only members, large displacement / plasticity |
| `Beam2DEulerBernoulli`, `Beam2DCorotational` | `elements.beams` | 1-D→2-D | 3 | Frames/beams, linear or large-rotation |
| `Beam3DEulerBernoulli` | `elements.beams3d` | 1-D→3-D | 6 | 3-D space frames |
| `Quad4PlaneStress`, `Quad8PlaneStress` | `elements.solids` | 2-D | 2 | Thin in-plane loaded plates/brackets |
| `Quad4MindlinPlate` | `elements.plates` | 2-D | 3 | Out-of-plane bending plates |
| `Quad4Laplace` | `elements.scalar` | 2-D | 1 | Scalar fields: membrane, steady heat conduction, Poisson; with the mass matrix the wave and heat equations (DOF name `"u"`; `assemble_stiffness(k)`, `assemble_mass(rho)`, a source by `M @ q` or `source_vector`) |
| `Shell4MITC` | `elements.shells` | 2-D→3-D | 6 | Combined membrane + bending (curved shells) |
| `Quad4Marguerre` | `elements.shells_marguerre` | 2-D→3-D | 5 | Experimental geometrically nonlinear shallow shells with MITC4 shear |
| `Tet4Solid3D`, `Tet10Solid3D`, `Hex8Solid3D`, `Hex20Solid3D` | `elements.solids` | 3-D | 3 | General 3-D solids |
| `Hex8PlasticJ2`, `Tet4NeoHookean` | `elements.nonlinear_solids` | 3-D | 3 | Elastoplastic / hyperelastic solids |
| `Hex8SolidTL`, `Hex20SolidTL` | `elements.hex_tl` | 3-D | 3 | Large-displacement 3-D solids (St. Venant-Kirchhoff, Total Lagrangian), with batched kernels. `Hex8SolidTL` shear-locks in bending (tip deflection 0.28 to 0.80 of Timoshenko for a 30:1 strip); `Hex20SolidTL` does not (0.90 to 0.98) and reproduces the large-deflection cantilever (elastica) to 3e-4 (tip deflection) and 4e-4 (shortening). Keep the default 3x3x3 rule for `Hex20SolidTL`: `gauss_order=2` warns because a single row of elements has a singular tangent. Pass the total force to `add_nodal_force` |
| `Quad4PlaneStressTL` | `elements.nonlinear_solids` | 2-D | 2 | Large-displacement plane-stress plates (St. Venant-Kirchhoff, Total Lagrangian); shear-locks in bending like `Quad4PlaneStress`, and `solve_nonlinear_static` needs `thickness=` passed to the call |
| `GapContactPenalty`, `GapContactCurvedFriction` | `elements.contact` | — | — | Contact/boundary constraints |

Every registered element is also available by string name via
`fea_engine.elements.ELEMENT_REGISTRY["quad8_plane_stress"]`, etc. —
useful if you're picking an element type at runtime rather than
importing the class directly.

<a id="s-13-marguerre"></a>

### Geometrically nonlinear shallow shells with Quad4Marguerre

`Quad4Marguerre` is experimental. Static element, curved-strip and distributed-load checks have passed. Full panel transient qualification is pending.

Use `Quad4Marguerre` for a shallow reference surface with small membrane
strains, moderate rotations, and linear elasticity. The mesh nodes carry
the initial rise in their global `z` coordinates. Use counterclockwise
quads in the projected `x, y` plane. The DOF order is
`ux, uy, w, betax, betay`, with `uz` accepted as an alias for `w`.
Construct the element directly or look it up as
`ELEMENT_REGISTRY["quad4_marguerre"]`.

The following example assembles the initial stiffness and consistent
mass of a panel with a shallow parabolic rise in the `x` direction.

```python
# Units: SI (m, N, Pa)
import numpy as np

from fea_engine import D_mindlin_plate, D_plane_stress, FESystem, Material, Quad4Marguerre
from fea_engine.mesh import Mesh, rectangle_mesh

length, width, h, rise = 0.3, 0.2, 0.001, 0.004
material = Material(E=70e9, nu=0.33, rho=2700.0)
flat_mesh = rectangle_mesh(length, width, 6, 4)
xy = flat_mesh.nodes
x = xy[:, 0] / length
mesh = Mesh(np.column_stack((xy, 4 * rise * x * (1 - x))), flat_mesh.elements, dim=3)

element = Quad4Marguerre()
system = FESystem(mesh, element, thickness=h)
bending, shear = D_mindlin_plate(material, h)
constitutive = (h * D_plane_stress(material), bending, shear)
system.assemble_stiffness(constitutive)
system.assemble_mass(np.diag([material.rho * h] * 3 + [material.rho * h**3 / 12] * 2))
```

The three constitutive matrices already include their thickness factors.
For nonlinear statics, apply the supports and pass the same tuple to
`solve_nonlinear_static`. To recover strain, call
`element.surface_strain_points(coords, u_elem, h)` on an element state.
Each result includes a quadrature weight based on projected area, top
and bottom strain vectors `(exx, eyy, gxy)`, and a projected point
coordinate. The top surface is on the positive-`w` side.

The element supports the batched kernels (see
[Batched nonlinear element kernels](#s-17b) below): pass `vectorized=True`
to `assemble_internal_force` and `assemble_tangent_stiffness`, or set
`system.batched = True`. Its batched kernels compute their own shell
geometry (`batch_uses_geometry = False`), so `FESystem` hands them only
the DOF map. On a 24 x 24 curved panel the batched force agreed with the
element loop to 7e-16 (tangent 2e-15) and was about 45 times faster.

The element has passed static element, curved-strip and distributed-load
convergence checks. The point-load roof closely matched the reference
load path, with one recorded miss on the limit-deflection criterion.
Full panel transient qualification is pending. See the
[API reference page](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html#mod-elements-shells-marguerre-py) for
the verification results and interface details.

<a id="s-14"></a>

## 📌 Boundary conditions and loads

Boundary conditions and loads attach directly to the `FESystem`/`Mesh`
pair, not to a separate object: `sys.fix_dofs(node_ids, dof_indices)`
constrains degrees of freedom, and `sys.add_nodal_force(node_ids,
dof_index, total_force)` distributes a total force across a set of
nodes (both used already in the Quickstart above). Time-varying and
distributed load types (`TimeHistoryLoad`, `HarmonicLoad`, `PSDLoad`)
are covered in "Time Integration" and "Solvers" below, since which load
type you use is tied to which `solve_*` call you're driving.

**Names instead of indices.** Every element has named DOFs (`sys.dof_names`
gives `('ux', 'uy')` for plane stress, `('uy', 'rz')` for an Euler-Bernoulli
beam), and meshes keep named node sets:

```python
mesh.select_nodes(x=0.0, name="root")            # register a node set by coordinate
mesh.select_nodes(x=0.4, name="tip")
sys.fix_dofs("root", ["ux", "uy"])               # names, indices or a mix; set names or node ids
sys.add_nodal_force("tip", "uy", -2e4)
```

Bad input fails loudly: an empty selection, a node outside the mesh or a DOF the element does not have
raises a `ValueError` that names the problem, and a rejected call leaves no half-applied constraints.
A repeated `assemble_stiffness` replaces the matrix (with a one-time warning); pass `accumulate=True` to
add on purpose.

**Prescribed displacement.** `sys.fix_dofs("tip", ["ux"], value=1e-4)` prescribes a nonzero value in
`solve_static` (and `form_linear_system`); the nonlinear drivers treat it as zero, so use
`solve_nonlinear_displacement_control` there.

**Springs.** `sys.add_spring("tip", "uy", 5.0e6)` attaches a grounded spring to every node of the set
(`u_ref=` places the support at a displacement). On the Quickstart plate, the mean tip deflection changes from -1.797e-4 m to -1.134e-4 m.

**Elastic foundation (Winkler / Robin).** `sys.add_elastic_foundation("bottom", "uy", k, thickness=0.02)`
adds the boundary term `k (u - u_ref)` over every element edge (2-D) or face (3-D) whose nodes lie in the
set. `k` is a number or a function of position, `u_ref=` is the displacement the foundation rests on, and
you can pass explicit facets instead of a node set.

**Linear constraints.** `sys.add_constraint([(node, dof, coefficient), ...], value)` imposes
`sum c_i u_i = value`, and `sys.tie(slave_nodes, master_nodes, dofs, offset=...)` ties matching nodes (use
the period as `offset` for periodic boundaries):

```python
a = mesh.select_nodes(x=0.4, y=0.0)[0]           # the two tip corners
b = mesh.select_nodes(x=0.4, y=0.2)[0]
sys.add_constraint([(a, "ux", 1.0), (b, "ux", -1.0)])      # u_a = u_b: the end face stays flat in x
U = sys.solve_static()                           # mean tip deflection becomes -8.48e-5 m (stiffer)
sys.clear_constraints()
```

Constraints are eliminated exactly, so the reduced system stays symmetric positive definite (no multipliers,
no penalty error), chains of constraints work, and terms on prescribed DOFs move to the right-hand side.
Inconsistent constraints raise a `ValueError`.

> [!NOTE]
> Springs and foundations become part of the stiffness matrix, so every solver sees them, the nonlinear
> drivers included, and they survive re-assembly. Constraints are supported by `solve_static`,
> `solve_modal` and `form_linear_system`; the other solvers (transient, harmonic, buckling, nonlinear) raise
> `NotImplementedError` instead of silently ignoring them. `reactions` reports the `fix_dofs` supports only.

<a id="s-15"></a>

## 🧮 Solvers

All of the recipes below assume `sys = FESystem(mesh, elem,
thickness=...)` and `sys.assemble_stiffness(D)` have already run.

**Static:**
```python
U = sys.solve_static()
```

**Bring your own solver: the reduced linear system.** `sys.form_linear_system()` hands you the constrained
system (fixed DOFs removed, prescribed values and linear constraints already folded into the right-hand
side) so you can use any solver, preconditioner or reduced model without redoing the bookkeeping:

```python
rs = sys.form_linear_system()                # rs.K, rs.F: the free-DOF system (624 x 624 for the Quickstart plate)
u_free = my_solver(rs.K, rs.F)               # any solver you like
U = rs.recover(u_free)                       # full FEField, prescribed values and constrained DOFs filled in
Mff = rs.reduce_matrix(sys.M)                # reduce another matrix (mass, damping) the same way
```

`rs.solve()` runs the package's own direct solve, and `rs.residual(u_free)` checks a candidate. With PyTorch
installed, `rs.solve(backend="torch", device="cuda", method="cg")` solves on the GPU (float64; `method="dense"`
or `"auto"` also available; constraints are already eliminated in `rs.K`), and `K, F = rs.to_torch()` hands the
system to your own torch code. Stress recovery is batched by default; `system.stress(U, backend="torch")` runs it
on torch, and `system.von_mises_tensor(U)` returns a differentiable tensor for optimisation. This is the
counterpart of MFEM's `FormLinearSystem` / `RecoverFEMSolution`, and it is the natural entry point for
feeding `rom_engine`.

**Choosing a solve backend — SciPy (default) vs PyTorch, CPU vs GPU:**

`solve_static()` doesn't hardcode a linear-algebra engine. `FESystem`
takes two extra, independent constructor arguments that pick one:
`backend="scipy"` (default) or `backend="torch"`, and, only when using
torch, `device="cpu"` (default) or `device="cuda"`. Both engines are
complete, separately validated implementations that stay available side
by side — choosing one never removes or hides the other, and the choice
is made once, explicitly, when you build the `FESystem`:

```python
# default -- SciPy, unchanged from every earlier example in this guide
sys = FESystem(mesh, elem, thickness=0.02)                          # backend="scipy" implicit
U = sys.solve_static()

# PyTorch, on CPU
sys = FESystem(mesh, elem, thickness=0.02, backend="torch")         # device="cpu" implicit
U = sys.solve_static()

# PyTorch, on GPU -- the ONLY thing that changes is device=
sys = FESystem(mesh, elem, thickness=0.02, backend="torch", device="cuda")
U = sys.solve_static()
```

For `solve_static()`, the CPU/GPU choice is `device="cpu"` or `device="cuda"` on that `backend="torch"` construction call. The mesh, element, material, loads and boundary conditions stay the same. `device="cuda"` needs a CUDA-enabled PyTorch install, a matching driver, and a supported NVIDIA GPU. A Quickstart plate solved on a GTX 1050 agreed with SciPy to about 2e-17. Other analyses do not all follow this same switch; the table below is the coverage list.

`sparse=` combines with `backend=` to pick which torch routine actually
runs:

| `sparse` | `backend="torch"` routine |
|---|---|
| `False` | dense `torch.linalg.solve()` |
| `True` | Jacobi-preconditioned sparse Conjugate Gradient on a `torch.sparse_csr_tensor` — requires the assembled system to be SPD, true for the ordinary well-constrained linear-elastic case |

A few things worth knowing: `backend="torch"` needs the optional `torch`
dependency — `FESystem(..., backend="torch")` raises `ImportError`
**immediately at construction** if torch isn't importable in that
environment, rather than failing later inside `solve_static()` after
assembly work is done. `FESystem(..., backend="torch")` selects the linear algebra used by `solve_static()`. It does not move the rest of an analysis onto PyTorch. A prescribed nonzero displacement is supported by the SciPy and `backend="auto"` static paths; the torch static path raises if a fixed value is not zero.

| Operation | SciPy / NumPy | Torch CPU | Torch CUDA |
|---|---|---|---|
| Linear static solve | Yes, default | Yes | Yes, if CUDA is available |
| Modal, buckling, linear transient, harmonic, explicit transient | Yes | SciPy path unchanged | Same |
| Static nonlinear Newton drivers | NumPy assembly | `method="autograd"` where the element implements it | Same |
| Nonlinear transient drivers | Yes | Newton linear solve only; assembly stays NumPy | That solve can use CUDA |
| Batched total-Lagrangian kernels | Yes | Separate torch kernels; Newton drivers stay NumPy | CUDA kernels exist |
| Balanced truncation and Hankel values | Yes | Yes | Yes |

`solve_nonlinear_transient(..., backend="torch")` rejects `sparse_tangent=True`. `ReducedSystem.solve(backend="torch", device=...)` is a separate call on the condensed system from `form_linear_system()`. Stress recovery has its own `backend="torch"` argument. A kernel timing is not an end-to-end simulation timing. See `torch_sparse_solver.py` and the tests named in "Differentiability and GPU backends".

**Free vibration (natural frequencies / mode shapes):**
```python
sys.assemble_mass(mat.rho * np.eye(2))   # rho*np.eye(dof_per_node) for 2-D/3-D continuum; rho*A for beams
freq_hz, mode_shapes = sys.solve_modal(n_modes=3)
```
Confirmed by running the cantilever from the Quickstart with mass
assembled: `freq_hz = [126.87, 459.35, 485.05]` Hz for the first three
modes.

**Harmonic / frequency response:**
```python
from fea_engine.loads import HarmonicLoad
sys.assemble_mass(rho_data); sys.assemble_damping(damping)
load = HarmonicLoad(LoadPattern(node_ids, dof_index), F0=1000.0)
F0_vec = load.force_vector(sys.n_dof, sys.npn)
U = sys.solve_frequency_sweep(2*np.pi*freqs_hz, F0_vec)          # Bode/FRF sweep
```

**Random vibration (PSD input):**
```python
from fea_engine.loads import PSDLoad
psd_load = PSDLoad(LoadPattern(node_ids, dof_index), freqs_hz, psd_input)
F0_unit = psd_load.force_vector(sys.n_dof, sys.npn)
S_out, sigma = sys.solve_random_vibration(freqs_hz, psd_input, F0_unit, output_dof=target_dof)
```

<a id="s-15a"></a>

## 📊 Results as fields: stress, reactions, series, units, plots, export

`solve_static`, `solve_modal` (mode shapes) and `solve_harmonic` return an `FEField`: an ordinary `ndarray`
(slicing, arithmetic, norms and saving behave exactly as before) that also knows its DOF names, node count,
mesh and unit label. For any result you computed some other way, `sys.field(vector)` wraps it.

```python
sys.units = "SI"                                    # unit LABELS only: nothing is converted ("MM_N_TONNE" also exists)
U = sys.solve_static()                              # FEField, U.units == "m"
U.component("uy", nodes="tip").mean()               # -1.797e-04 on the Quickstart plate: named access, node-set names or node ids
U.nodal                                             # (n_nodes, dofs_per_node) view
U.magnitude(nodes="tip")                            # |translation| per node
U.to_dataframe()                                    # pandas table with coordinates (needs pandas)
U.plot("uy", deform=True, scale=100)                # contour on the mesh; beams give a line plot (needs matplotlib)
```

**Derived results are fields too.** Stress is computed at the integration points with the `D` you assembled
(spatially varying coefficients included) and projected to the nodes:

```python
S  = sys.stress(U)                  # components sxx, syy, sxy (2-D) or sxx, syy, szz, sxy, syz, sxz (3-D)
vm = sys.von_mises(U)               # scalar field "von_mises" (2-D: plane="stress", or "strain" with nu=)
e  = sys.strain(U)                  # exx, eyy, gxy (engineering shear)
R  = sys.reactions(U)               # K U - F at the fixed DOFs, zero elsewhere

S.component("sxx").max()            # 6.49e+07 Pa on the Quickstart plate; S.unit_of("sxx") == "Pa"
vm.component("von_mises").max()     # 6.21e+07 Pa
R.component("uy", nodes="root").sum()    # +20000.0 N: balances the -2e4 N tip load
sys.stress(U, at="elements")        # (n_elements, 3) element averages, handy for cell data
```

Supported for stress and strain: Quad4, Quad8, Tri3, Tri6 plane stress and Hex8, Hex20, Tet4, Tet10 solids.
Nodal values on a boundary are smoothed estimates, not exact boundary stresses (the method is described in
`fea_engine.recovery`'s docstring).

**Load paths and time histories.** `FieldSeries` wraps a `(n_steps, n_dof)` history so it reads the same way:

```python
path = sys.series(history, steps=load_factors, step_name="load factor")
path.history("uy", "tip", reduce="mean")        # the load-displacement curve as an array
path.at(0.5).component("uy", "tip").mean()      # the step nearest 0.5
sys.modal_series(5).at(120.0)                   # the mode closest to 120 Hz
```

The drivers' own return values are unchanged; `series` is a wrapper you opt into.

**Export to ParaView.** No dependency beyond NumPy:

```python
fea_engine.export.write_vtu("plate", {"u": U, "stress": S, "vm": vm, "R": R})   # plate.vtu
fea_engine.export.write_series("run/disp", path)                                 # run/disp.pvd + run/disp_0000.vtu ...
```

Translations are written as one 3-component vector named after the field, other DOFs and stress components
as scalars, mode shapes as one array per mode, complex fields as `_re` / `_im` / `_abs`. Quadratic elements
are drawn through their corner nodes by default (correct for every node ordering); `high_order="native"`
writes true quadratic cells and assumes VTK's node order, so check Tet10 and Hex20 on a small model first.

**3-D visualization with PyVista.** For interactive or off-screen 3-D plots (contours, deformed shape, colorbar),
install the optional extra (`pip install -e ".[viz]"`). `fea_engine.visualization` converts a `Mesh` /
`MultiBlockMesh` to a `pyvista.UnstructuredGrid` and plots a field on it; a plain `import fea_engine` never
imports PyVista.

```python
from fea_engine.visualization import to_pyvista, plot_field, plot_deformed, save_vtk

U  = sys.solve_static()
vm = sys.von_mises(U)

plot_field(mesh, vm, component="von_mises", U=U, scale="auto")        # stress contour on the deformed mesh
plot_deformed(mesh, U, scale="auto")                                  # displacement magnitude + undeformed outline
plot_field(mesh, "ux", U=U, screenshot="ux.png", show=False)          # headless: render to a PNG, no window
grid = to_pyvista(mesh, point_data={"vm": vm.component("von_mises")}) # the raw pyvista grid, for your own filters
save_vtk(mesh, "result.vtu", U=U)                                     # open in ParaView
```

`field` can be a registered array name, `"displacement"`, `"ux"`/`"uy"`/`"uz"`, an `FEField` (pick one component
with `component=`), or a plain array of length `n_nodes` (point data) or `n_elements` (cell data). `scale` is the
displacement magnification; `"auto"` draws the largest displacement as 10 % of the model size. Supported cells are
line2, tri3, quad4, tet4, hex8, tri6, quad8, tet10 and hex20. Pass the `FESystem` (or `formulation=`) so beams,
plates and shells map named translational DOFs: a 2-D Euler beam's `uy` warps in y, a Mindlin plate's `w` in z, a
3-D beam keeps `(ux, uy, uz)` even when `mesh.dim == 1`. Four-node shells in 3-D are drawn as quads, not tets.
fea_engine's node order for the quadratic cells is the VTK order (checked in `tests/test_pyvista_plot.py`). On a
headless Linux machine run under a virtual display: `xvfb-run -a python script.py`. This is separate from
`U.plot(...)` (matplotlib) and from `export.write_vtu` (no dependencies, writes ParaView files without PyVista).

**Supports, loads, probes, iso-surfaces.** `plot_model(sys, U=U, field=vm, component="von_mises", scale="auto")`
draws the deformed mesh with constrained nodes and applied-load arrows. `sample_over_line` / `plot_over_line`
return a field along a segment (a probe of nodal `x` on a box recovers `x`). `contour_field` / `plot_isosurface`
extract iso-surfaces of a 3-D field. See `examples/gallery/fea_16_pyvista_model.py`.

**Animations.** `animate_history` writes one frame per row of a `(n_steps, n_dof)` history (a transient from
`solve_transient_implicit`, a load-step or arc-length path, a ROM reconstruction) to a GIF or MP4; `animate_mode`
oscillates a mode shape. The colour limits and the displacement magnification are computed once over all frames, so
colours and scale stay comparable from frame to frame, and `field` can be a callable, evaluated per frame:

```python
from fea_engine.visualization import animate_history, animate_mode

freq, shapes = sys.solve_modal(n_modes=3)
animate_mode(mesh, shapes[:, 0], "mode1.gif", freq=freq[0])                       # GIF output uses imageio (in the `.[viz]` extra)
t, U = sys.solve_transient_implicit(load, T_total, dt)
animate_history(mesh, U, "response.gif", times=t, n_frames=60,                    # 60 evenly spaced steps
                field=lambda W: sys.von_mises(W), component="von_mises")         # stress, evaluated per frame
```

MP4 output additionally needs `imageio-ffmpeg`. The returned dict has `n_frames`, `clim` and `scale`.

**Slices, clips and thresholds (3-D meshes).** To see inside a solid, `plot_slice` (one plane, or `n_slices=k`
parallel planes across the span), `plot_clipped` (one side of a plane) and `plot_threshold` (only the cells whose
field is in a range, e.g. the highly stressed region) take the same `field`, `U` and `scale` as `plot_field`; the
geometry functions `slice_field`, `clip_field` and `threshold_field` return the PyVista objects themselves:

```python
from fea_engine.visualization import plot_slice, plot_threshold

plot_slice(mesh, vm, component="von_mises", normal="x", n_slices=3, U=U, scale="auto")
plot_threshold(mesh, vm, (0.5 * vm_max, None), component="von_mises", U=U, scale="auto")
```

**Full-order versus reduced-order.** `compare_fields(mesh, U_full, U_rom)` draws the full-order field, the reduced
field and the pointwise error side by side (shared colour limits for the first two, its own colorbar for the error)
and returns `(plotter, metrics)` with `rel_l2`, `rel_max`, `max_abs_error` and `rel_l2_displacement`. The error of a
displacement is the norm of the vector difference, not the difference of magnitudes. `field_error` returns the same
numbers without plotting. With a POD basis `V` (for example from `rom_engine.pod.PodBasis`) and a full-order solution
`U`:

```python
from fea_engine.visualization import compare_fields

U_rom = V @ (V.T @ U)                                   # projection of U onto the basis (best a rank-r basis can do)
plotter, met = compare_fields(mesh, U, U_rom, screenshot="rom_vs_fom.png", show=False)
print(met["rel_l2_displacement"])                       # 2.9e-02 at rank 1, 5.0e-04 at rank 4 in gallery script 8
```

The numbers in the last comment are measured by `examples/gallery/fea_08_pyvista_animation_sections_rom.py` (a 2-D
cantilever, POD of 8 static load cases); `U_rom` for a ROM that is solved rather than projected is its reconstruction
`V @ q`.

<a id="s-15b"></a>

## 🧪 Spatially varying materials

Material, density and thickness normally take one value for the whole mesh (or one per block). A coefficient
makes any of them depend on position:

```python
from fea_engine import coefficients as cf

# Young's modulus grows 3x from bottom to top; the constitutive matrix is rebuilt from the local material
D = cf.from_material(lambda x: Material(E=70e9 * (1 + 2 * x[1] / 0.2), nu=0.3, rho=2700.0),
                     D_plane_stress, at="gauss")
sys.assemble_stiffness(D, thickness=0.02)
sys.assemble_mass(cf.by_position(lambda x: 2700.0 * (1 + x[1] / 0.2) * np.eye(2), at="gauss"), thickness=0.02)

# a tapered plate, and one value per element (for example from a topology-optimisation density field)
sys.assemble_stiffness(D_plane_stress(mat), thickness=cf.by_position(lambda x: 0.02 * (1 - 0.5 * x[0] / 0.4)))
sys.assemble_stiffness(cf.by_element([D_plane_stress(m) for m in element_materials]), thickness=0.02)
```

`at="centroid"` (the default) evaluates once per element, so the coefficient is piecewise constant and works
with every element. `at="gauss"` evaluates at each integration point, which integrates a smoothly graded
material properly inside each element; it is available for the Quad4, Quad8, Tri3, Tri6, Hex8, Hex20, Tet4
and Tet10 elements with full integration. A constant coefficient reproduces the plain assembly. Stress
recovery re-uses the coefficient that was assembled, so `sys.stress(U)` is consistent without extra
arguments. Coefficients cover linear assembly only (not `vectorized=True`, and not the nonlinear drivers).

<a id="s-15c"></a>

## 🔁 Parameter sweeps and shared solver options

**One options object for every nonlinear driver.** `NewtonOptions` carries the convergence settings
(`tol`, `max_iter`, `du_tol`, `energy_tol`, `line_search`, `verbose`) and every nonlinear and contact driver
accepts it as `options=`. Fields the chosen driver does not have are ignored, and an explicit keyword always
wins over the options object:

```python
opts = NewtonOptions(tol=1e-9, max_iter=40)
lf, hist = solve_nonlinear_static(sys, mat, n_steps=10, options=opts)
lf, hist = solve_nonlinear_arc_length(sys, mat, delta_L=0.05, n_steps=40, options=opts)
```

**Large nonlinear models.** Batched assembly and the sparse Newton path are described in [Batched nonlinear element kernels](#s-17b). On 2 CPU cores, a 3362-DOF plane-stress plate took 609 ms for the dense solve and 18 ms for sparse LU. A 20,402-DOF plate, 3.3 GB as a dense tangent, assembled and solved with a 51 MB peak. The optional torch kernels are in the same chapter.

**Constraints and ties in nonlinear analysis.** Linear constraints (`add_constraint`, `tie`) are eliminated exactly (`u = T q`), so
`solve_nonlinear_static` and `solve_nonlinear_arc_length` accept them and return displacements in the full numbering; for
`solve_nonlinear_displacement_control` use `es = sys.eliminate_constraints()`, pass `es` as the system (the control DOF is then an index into
`es.independent_dofs`) and expand the result with `es.expand(...)`. Constraints must be homogeneous and prescribed values zero; the
transient driver is not supported. A plate built in two halves and tied agrees with the one-piece plate to 9e-16 in a large-displacement test.

**Many contact pairs at once.** `ContactSet2D` (node to segment) and `ContactSet3D` (node to triangle) hold all pairs and evaluate
force and tangent in array form; the law is the one of `NodeToSegmentContact2D` / `NodeToSurfaceContact3D` (frictionless penalty), the pair list is fixed:

```python
from fea_engine import ContactSet3D
pairs = ContactSet3D.from_search(nodes, slave_nodes, master_triangles, search_radius=0.45, k_p=400.0)   # KD-tree broad phase
sys.add_contact_set(pairs)          # force, dense and CSR tangent now include it; also with vectorized / sparse_tangent
print(pairs.describe())             # says if smoothing or nearest-candidate selection is on (both off by default)
```

With 1152 pairs the contact force was 92x and the contact tangent 69x faster than one element per pair (2 cores). Penalty
caveat measured on a two-block test model: the default consistent (Gauss-Newton) tangent made Newton stall for `k_p` of about 0.7 E and above
(the per-element registration does the same); `consistent_tangent=False` or `smoothing_length > 0` converged there.

**Element responses for hyper-reduction.** `sys.element_forces(u, mat, elements=None)` and `sys.element_tangents(...)` return one row per element
(batched kernels where available); `element_forces_local(elements, U_local, mat)` takes the element displacements directly.
`rom_engine` has matching `ecsw_training_matrix_batched`, `ECSW.fit_batched` and `nonlinearity_indicator_batched`
(training matrix about 90-110x faster on a 400-element plate; same selected elements as the per-element route).

**Independent runs in parallel.** `fea_engine.batch.map` runs a function over a list of cases, in order,
serially or on threads or processes, and can collect failures instead of stopping:

```python
tips = fea_engine.batch.map(solve_case, [-1e4, -2e4, -4e4], n_jobs=4, backend="process")
# [-8.98e-05, -1.80e-04, -3.59e-04]   (linear in the load, as it must be)
out = fea_engine.batch.map(solve_case, loads, on_error="collect")     # failed items come back as batch.Failed; on_error="raise" raises BatchError
```

With `backend="process"` the function must be defined at module level (a Windows requirement); threads accept
closures. A failure is reported with the index of the item that caused it.

<a id="s-15d"></a>

## 📏 Benchmarks and convergence studies

The package is checked against references that do not come from itself (`fea_engine/tests/test_benchmarks_convergence.py`):

| Check | Reference | Result |
|---|---|---|
| Patch test, distorted meshes | exact linear displacement field | all eight continuum elements, error about 1e-15 |
| Pure bending of a beam | exact elasticity solution | Quad8 and Tri6 exact; Quad4 and Tri3 converge at second order |
| Cantilever vibration | closed-form Euler-Bernoulli frequencies | fourth-order convergence |
| Fixed-free bar vibration | closed-form axial frequencies | second-order convergence |
| Shear-flexible beam | Timoshenko tip deflection | second-order convergence |
| Large deflection | cantilever elastica, SciPy quadrature | 0.30172 and 0.05643 of the length |

For your own mesh studies, `fea_engine.convergence` measures the observed order:

```python
from fea_engine import convergence as cv
study = cv.run_study(lambda n: tip_ratio(n), [8, 16, 32], exact=1.0)     # tip_ratio(n): your solve at n elements
print(study)
#   n        h          value          error      order
#   8       0.125      0.88888889    1.1111e-01
#  16      0.0625      0.96955903    3.0441e-02     1.87
#  32     0.03125      0.99218914    7.8109e-03     1.96
# fitted order 1.915
```

That table is the Quad4 beam in pure bending: it is too stiff on a coarse mesh (bending locking) and then
converges at second order. Without `exact=` the error is measured against the finest level.
`cv.richardson(h1, u1, h2, u2, order)` extrapolates to zero element size.

<a id="s-16"></a>

## 🕒 Time integration

**Implicit and explicit transients (impact, earthquake, general
transients):**
```python
from fea_engine.damping import RayleighDamping
from fea_engine.loads import TimeHistoryLoad, LoadPattern

sys.assemble_mass(rho_data)
damping = RayleighDamping.calibrate(omega_i, omega_j, zeta=0.02)
sys.assemble_damping(damping)
load = TimeHistoryLoad(LoadPattern(node_ids, dof_index), time_fn=lambda t: ...)

t, U_hist = sys.solve_transient_implicit(load, T_total, dt)     # unconditionally stable, pick dt for accuracy

sys.assemble_lumped_mass(rho_data)
dt = 0.4 * sys.critical_timestep()                               # stability-limited
t, U_hist = sys.solve_transient_explicit(load, T_total, dt)
```

**Modal superposition** (many repeated load cases on a linear system):
```python
sys.assemble_mass(rho_data)
t, U_hist, freq_hz = sys.solve_modal_superposition(load, T_total, dt, n_modes=8, zeta=0.02)
```

**Explicit dynamics for nonlinear models — impact/blast-scale
transients:** §"Time integration" above covers *linear* dynamics. For a
nonlinear element (large deflection, plasticity, contact) under a fast
transient — impact, blast, drop test — reach for
`solve_transient_explicit_nonlinear` instead of the implicit
`solve_nonlinear_transient` covered under Nonlinear Analysis below: it
uses the same central-difference recursion as the linear explicit
driver, but evaluates the *nonlinear* internal-force vector at each step
instead of a fixed `Kff @ d`. Because that internal force is evaluated
at the already-known current state, there's no Newton loop at all — the
cost per step is one `assemble_internal_force()` call, nothing else. The
trade-off, as always with explicit integration, is conditional
stability: `dt` must stay below the mesh's critical timestep or the
solution blows up.

```python
# Units: SI (m, N, Pa)
from fea_engine import Material, D_plane_stress, Quad4PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh
from fea_engine.nonlinear_solver import solve_transient_explicit_nonlinear

mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
D = D_plane_stress(mat)
mesh = rectangle_mesh(Lx=0.4, Ly=0.2, nx=8, ny=4)
sys = FESystem(mesh, Quad4PlaneStress(), thickness=0.02)
sys.fix_dofs(mesh.nodes_on_line(axis=0, value=0.0), [0, 1])
sys.assemble_lumped_mass(mat.rho * np.eye(2))

# cheap, O(n_elements) local estimate -- no K/M assembly needed
c_e = np.sqrt(mat.E / (mat.rho * (1 - mat.nu**2)))   # plane-stress wave speed
dt_crit = sys.critical_timestep_local(wave_speed=c_e)
dt = 0.5 * dt_crit                                     # extra safety margin

tip = mesh.nodes_on_line(axis=0, value=0.4)
tip_dofs = sys.npn * np.asarray(tip) + 1   # uy is local DOF 1; numbering is npn * node + local DOF

class ConstLoad:
    def force_at(self, t, n_dof, npn):
        F = np.zeros(n_dof)
        F[tip_dofs] = -20000.0 / len(tip)
        return F

t_hist, U_hist = solve_transient_explicit_nonlinear(sys, D, ConstLoad(), T_total=200 * dt, dt=dt)
```

Run as written (32 elements, 90 DOF): `dt_crit ≈ 8.2996e-06 s`, so
`dt ≈ 4.1498e-06 s`, 201 recorded steps, tip
displacement peaking at `≈ 6.742e-06 m` under the abrupt load (the
dynamic overshoot above the static value — a plain step load excites a
structure's own free-vibration response on top of its eventual static
equilibrium, which is exactly what you'd expect physically).

Two notes on scope: `critical_timestep_local()` needs a per-element wave
speed you supply (material representations vary too much across element
families for one formula to fit all of them) — `sqrt(E/rho)` for a
bar/beam's axial wave speed, `sqrt((lambda + 2*mu)/rho)` for a 3-D
solid's dilatational wave speed, the plane-stress form above for a
membrane. And for a path-dependent material (plasticity), call
`sys.init_state()` first, same convention as the implicit nonlinear
drivers below — `commit_all_states()` is called automatically once per
step internally. See `fea_engine/docs/consolidated_future_roadmap.md`
for the corotational-shell extension and the full derivation.

<a id="s-17"></a>

## 🌀 Nonlinear analysis

Four drivers in `nonlinear_solver.py`, all calling the same
`assemble_internal_force()`/`assemble_tangent_stiffness()` machinery
regardless of *which* nonlinearity (geometric, material, contact) is in
play:

```python
from fea_engine.nonlinear_solver import (
    solve_nonlinear_static, solve_nonlinear_displacement_control,
    solve_nonlinear_arc_length, solve_nonlinear_transient,
)

# monotonic, pre-limit-point (large-deflection cantilever, etc.):
load_factors, U_hist = solve_nonlinear_static(sys, mat, n_steps=20)

# through a snap-through limit point, single meaningful control DOF:
U_hist, reaction_hist = solve_nonlinear_displacement_control(
    sys, mat, control_dof, u_target_array)

# through a limit point, general case (snap-back included) -- Crisfield arc-length:
load_factors, U_hist = solve_nonlinear_arc_length(sys, mat, delta_L=0.01, n_steps=60)

# nonlinear dynamic time integration (Newmark-Newton):
t, U_hist, V_hist, A_hist = solve_nonlinear_transient(
    sys, mat, load, T_total, dt, beta=0.25, gamma=0.5)
```

For a path-dependent element (plasticity), call `sys.init_state()` once
before the first solve, and pass a `load_factors=` sequence (rather than
a single ramp target) to trace a load/unload/reload history:

```python
sys.init_state()
lambda_seq = [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, 0.0]
load_factors, U_hist = solve_nonlinear_static(sys, mat, load_factors=lambda_seq)
```

> [!TIP]
> **If a step won't converge:** the first three drivers above (plus
> `solve_nonlinear_koiter_newton`/`solve_nonlinear_static_koiter_newton`)
> accept `line_search=True` (the default) to automatically retry a
> non-converging step with Armijo backtracking before raising, and
> `du_tol=`/`energy_tol=` to add displacement-increment/energy-error
> convergence checks on top of the default force-residual one. Both are
> opt-in extras layered onto the existing behavior, not replacements for
> it — see `fea_engine/README.md`'s "Newton-solver robustness knobs" note
> for the full detail.

See `fea_engine/README.md` sections I–L for contact (penalty and exact
Lagrange-multiplier formulations) and the full nonlinear driver
selection guidance.

For exact multi-node contact (static, dynamic, reduced) see the next chapter, "Unilateral contact"; for large nonlinear models, "Batched nonlinear element kernels and vectorised assembly".

<a id="s-17a"></a>

## 🧲 Unilateral contact: exact solvers, dynamics and contact ROMs

Both packages solve frictionless unilateral (Signorini) contact exactly, with Lagrange multipliers, on plain arrays. The convention everywhere is

```text
K u = f + Bᵀλ,    B u − c ≥ 0,    λ ≥ 0,    λ·(B u − c) = 0
```

`B` (m × n, sparse or dense) maps the displacements to the gaps, `c` is the obstacle offset, `λ` are the contact forces. `B = I` means every node may touch the obstacle. `fea_engine` solves the full-order problem; `rom_engine` reduces it and never imports `fea_engine`.

| You have... | Reach for... |
|---|---|
| A large sparse `K` and many possible contacts, static | `solve_contact_static_sparse` |
| A small problem, or you want the reference | `solve_contact_static` (`active_set`, `lemke`, `pgs`) |
| Impact or any transient with contact | `solve_contact_dynamics` (`scheme="bdf2"` for second order) |
| A nonlinear internal force with contact | `solve_contact_newton` |
| A scalar field (membrane, heat, Poisson) to test or demonstrate contact | the element `Quad4Laplace` |
| Contact as a penalty on an element mesh | `GapContactPenalty`, `NodeToSegmentContact2D`, `ContactSet2D` / `ContactSet3D` (see "Nonlinear analysis" and the batched-kernels chapter) |
| Many contact solves for varying obstacles or loads | `ContactROM` (static) and `ContactROM.solve_dynamic` (transient) in `rom_engine` |

### Static contact on a large sparse model

A membrane pushed onto a rigid obstacle, with the scalar element `Quad4Laplace` (one DOF `"u"` per node):

```python
import numpy as np, scipy.sparse as sp
from fea_engine import FESystem, Quad4Laplace, solve_contact_static_sparse
from fea_engine import mesh as meshlib

m = meshlib.rectangle_mesh(1.0, 1.0, 30, 30)
fes = FESystem(m, Quad4Laplace(), sparse=True)
fes.assemble_stiffness(1.0); fes.assemble_lumped_mass(1.0)
X = m.nodes
edge = np.flatnonzero((X[:, 0] < 1e-9) | (X[:, 0] > 1 - 1e-9) | (X[:, 1] < 1e-9) | (X[:, 1] > 1 - 1e-9))
fes.fix_dofs(edge, ["u"])
free = np.asarray(fes.free_dofs)
K = sp.csr_matrix(fes.K)[free][:, free]
M = sp.diags(sp.csr_matrix(fes.M_lumped).diagonal()[free]).tocsr()
f = -10.0 * (M @ np.ones(len(free)))                         # uniform pressure
c = np.where(np.hypot(X[free, 0] - 0.5, X[free, 1] - 0.5) < 0.2, -0.05, -10.0)   # a bump in the middle, far floor elsewhere
B = sp.identity(len(free), format="csr")

r = solve_contact_static_sparse(K, f, B, c)                  # route="auto"
print(r.ok, r.route, r.iterations, len(r.active))            # True reduced 2 111
print(r.gap.min(), r.lam.min())                              # both >= 0: the contact conditions hold
```

`solve_contact_static_sparse` is a primal-dual active-set (semismooth Newton) method; it never forms `B K⁻¹ Bᵀ`. It has three routes, each usable on its own:

| Route | When | Cost |
|---|---|---|
| `"reduced"` | `B` selects nodes (every row has one positive entry, distinct columns, e.g. `B = I`) | one sparse solve of the free block per iteration; the fast path |
| `"saddle"` | a general sparse `B` | one sparse saddle-point solve `[[K, −B_Aᵀ], [B_A, 0]]` per iteration |
| `"condensed"` | small problems; the dense reference | forms `B K⁻¹ Bᵀ` densely (about 8(n·m + m²) bytes) |

`route="auto"` picks `"reduced"` when `B` is a node selection and `"saddle"` otherwise; it never picks `"condensed"` by itself.

**When a route does not work for your problem, it says so.** A failing route never returns its last iterate as a solution. It returns `ok=False` with a `reason` (`"cycled"`, `"max_iter"`, `"singular"`, `"kkt"`, `"not_applicable"`, `"memory"`), a one-sentence `message` and a `suggestion` naming the next route to try:

```python
bad = solve_contact_static_sparse(K, f, B, c, route="reduced", max_iter=1)
print(bad.ok, bad.reason, bad.suggestion)     # False max_iter saddle
print(bad.message)                            # route 'reduced' failed (max_iter): no convergence in 1 iterations. Try route='saddle'.

r = solve_contact_static_sparse(K, f, B, c, route="reduced", max_iter=1, fallback=True)   # opt-in: try the next routes by itself
print(r.ok, r.route, r.fallbacks)             # True condensed ['reduced', 'saddle']
```

The dense route is only tried automatically when its memory estimate is at most `max_dense_bytes` (default 1e9). `active0=` takes a boolean mask or an index array of constraints assumed active at the start; pass `r.active_mask` from a previous solve to warm-start a nearby problem (a sweep over obstacles or loads).

> [!WARNING]
> There is no convergence guarantee when `K` is not an M-matrix (elasticity, for example). That is why failures are reported and `"condensed"` exists as the reference. Check `gap ≥ 0`, `λ ≥ 0` and `λ·gap ≈ 0` on anything you rely on.

`solve_contact_static(K, f, B, c, method="pdas")` calls the sparse solver; the other methods (`active_set`, `lemke`, `pgs`) are the dense solvers and are unchanged.

### Contact dynamics: first order or second order in time

```python
from fea_engine import solve_contact_dynamics
U, Lam = solve_contact_dynamics(M, K, lambda t: f, B, c, h=0.005, n_steps=200)                     # default: two_step, first order
U, Lam, info = solve_contact_dynamics(M, K, lambda t: f, B, c, 0.005, 200, scheme="bdf2", return_info=True)
print(info)            # ContactDynamicsInfo(scheme='bdf2', ok=True, failed_step=None, reason=None)
info.V                 # velocities, (n_steps + 1, n); None for two_step
U, Lam = solve_contact_dynamics(M, K, lambda t: f, B, c, 0.005, 200, scheme="bdf2", method="pdas")   # sparse solver per step, warm-started
```

`scheme="two_step"` (the default, unchanged) is the first-order scheme; `scheme="bdf2"` is a BDF1 first step followed by BDF2, with both effective matrices factored once and contact enforced at every step. If a contact solve fails in a BDF2 run, `info` carries `failed_step`, `reason` and `suggestion`, and the rows from that step on are NaN. `method="pdas"` is available for BDF2 only.

On a free `Quad4Laplace` membrane (15 × 15 elements, error at t = 2 against the exact modal solution) the error for dt = 0.01 / 0.005 / 0.0025 was 1.15e-2 / 2.96e-3 / 7.2e-4 for BDF2 (observed order about 2) against 0.162 / 0.0859 / 0.0454 for `two_step` (order about 1): 14x, 29x and 63x smaller (gallery example `fea_10`).

> [!CAUTION]
> BDF2 is **not contact-stabilised**. In a bar-impact test (h = 0.002) the BDF2 energy rose to 1.006 of the initial value and the wall force showed spikes during the impact; the default `two_step` never exceeded the initial energy but lost more (0.938 against 0.976 at the end). On impact problems, look at the energy history before trusting BDF2, and compare against `two_step`. Newmark contact dynamics is not available.

### Reduced contact models (`rom_engine`)

A contact ROM needs two bases: a POD basis `U` for the displacements and a **non-negative** basis `U_lam` for the contact forces (an SVD basis does not keep reduced multipliers non-negative, so a reduced solution could pull on the surface):

```python
from rom_engine import ContactROM, nonneg_dual_basis, active_snapshot_columns

Uf, Lf = solve_contact_dynamics(M, K, lambda t: f, B, c, 0.005, 120, scheme="bdf2")   # full-order trajectory
Ux = np.linalg.svd(Uf[1:].T, full_matrices=False)[0][:, :30]                          # POD displacement basis
act = active_snapshot_columns(Lf[1:].T)
Ul = nonneg_dual_basis(Lf[1:].T[:, act], 30).U                                        # NMF contact-force basis

rom = ContactROM(K, B, Ux, Ul, M=M)             # M only for dynamics
res = rom.solve(f, c)                           # static: one small LCP; res.u, res.lam
r = rom.solve_dynamic(lambda t: f, c, 0.005, 120)   # reduced BDF2 loop
print(r.ok, r.u.shape, r.kkt_residual.max())    # True (121, n) ~1e-18
```

`solve_dynamic` factors the reduced matrices once, warm-starts each LCP with the previous step's active set, and checks the reduced contact conditions at every step. A step whose KKT residual exceeds 1e-4 is reported as a failure (`r.ok`, `r.failed_step`, `r.message`; the rows from there on are NaN) instead of returning a wrong trajectory; the usual cause is a rank-deficient reduced constraint matrix, so check `rom.inf_sup_report()` and the basis sizes.

On a 324-DOF membrane obstacle problem (120 steps, up to 54 active constraints) the reduced trajectory had a relative error of 0.81% / 0.20% / 0.023% for `p = p_λ` = 10 / 30 / 40 against the full-order BDF2 run (gallery example `rom_07`). With complete bases it reproduces the full-order trajectory to 3.3e-11.

**Choosing snapshots for a parametric problem.** `greedy_contact_sampling(candidates, fom_solve, make_rom, indicator, max_snapshots)` picks full-order snapshots by the violation of the contact conditions, which needs no full-order solve per candidate:

```python
from rom_engine import greedy_contact_sampling, ContactConditionIndicator
ind = ContactConditionIndicator(K, B, f, weights=(1, 0, 0))     # cheap, cached form of the indicator
indicator = ind.for_parameter(obstacle)
rom, hist = greedy_contact_sampling(candidates, fom_solve, make_rom, indicator, max_snapshots=8)
print(hist.selected, hist.stop_reason)
```

`fom_solve` may return whole trajectories `(n, T)` and `(m, T)` (columns are concatenated in selection order; wrap a single-state indicator with `trajectory_indicator`); `pass_round=True` hands the round number to `make_rom` so basis sizes can follow `linear_basis_schedule`; `rel_tol` stops when the largest indicator is at most `rel_tol` times the largest after the first round. The `rel_tol` rule is the author's reading of line 15 of Algorithm 2 of Balajewicz, Amsallem and Farhat, which is printed with `>` and is probably a typo. `ContactConditionIndicator` prepares its force estimate once, and not at all for `B = I`; `contact_condition_indicator` stays as the reference function. In the static example of `rom_07`, greedy selection gave a mean error of 0.82% with 8 snapshots against 1.63% (median) for random selection; the indicator took 0.04 to 0.45 ms per call up to 40,000 constraints (`rom_engine/tests/contact_indicator_timing.py`).

For contact problems with a nonlinear internal force, `rom_engine` also has contact-aware ECSW (`fit_contact_aware_ecsw`), hybrid hyper-reduction on a reduced integration domain (`contact_rid.py`) and a linear/nonlinear partition with static condensation (`PartitionedModel`); see "ROM: hyper-reduction, substructuring, linear transients and validation".

### Measured, and what is not covered

| Claim | Measured |
|---|---|
| Sparse routes agree with the dense solvers | 5.4e-16 to 1.3e-15 on 361 to 3,481 unknowns (`fea_09`); 7.4e-15 between the two sparse routes at 39,601 unknowns |
| Scale | 39,601 unknowns, 9,425 active constraints, 30 iterations: `reduced` 4.5 s, `saddle` 7.6 s (12-CPU machine); the dense route needs about 25 GB and was not run |
| Against dense where both fit | 3,481 unknowns: `reduced` 0.17 s, `saddle` 0.22 s, dense 3.97 s (2 CPUs) |

Not covered: friction in the new solvers, Newmark contact dynamics, parametric prediction of the dynamic ROM, a dense-route run at 39,601 unknowns. Times come from single runs and are not asserted by any test.

**Frictional joints, interface reduction and component models.** `JenkinsContact` gives stick/slip/lift-off joint forces for harmonic balance; `ForcedHBM` with `forced_response_continuation` traces the forced damped response through folds, and `equivalent_properties_vs_force` extracts the resonance frequency and half-power damping per force level. `fit_harmonic_ecsw` selects joint elements from the harmonic force components and `residual_error_indicator` scores a reduced orbit without a full-order solve. `dual_craig_bampton`, `jim_craig_bampton`, `gram_schmidt_interface_modes`, `multistage_fourier_basis` and `trial_vector_derivative_basis` build reduced component bases, compared with `natural_frequency_errors` and `mac_diagonal`; `rubin_dual_basis` adds dual modes of the open-contact model. `ComponentBasis` and `ReducedAssembly` reduce non-matching components coupled by a mortar operator, `infer_contact_operators` learns SPD Craig-Bampton operators from data, and `compare_contact_models` tabulates errors and effective speed-up (`examples/contact_rom_comparison.py`).

Runnable examples: `fea_engine/examples/gallery/fea_09_sparse_obstacle_contact.py`, `fea_10_bdf2_contact_dynamics.py`, `rom_engine/examples/gallery/rom_07_contact_rom_dynamics.py`. Tests: `fea_engine/tests/test_contact_solvers_sparse.py` (28), `test_quad4_laplace.py` (17), `test_contact_dynamics_bdf2.py` (14); `rom_engine/tests/test_contact_dynamic_rom.py` (13), `test_contact_greedy.py` (13), `test_contact_indicator.py` (37). The full section with figures is in the repository `README.md`.

---

<a id="s-17n"></a>
## 📏 Stress intensity factors from formulas, and when they hold

For common cracks K is known from formulas. The module `fracture_assessment` holds them. They give a quick answer without a mesh, and they check the result of `fracture_parameters`. **For teaching and research only: not a replacement for BS 7910, R6 or API 579.**

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine.fracture_assessment import k_centre_crack, k_surface_crack, k_from_g, g_from_k

root_m = np.sqrt(1000)                                             # 1 MPa sqrt(m) = 31.62 MPa sqrt(mm)
K = k_centre_crack(stress=120, a=10, W=200)                        # plate 200 mm wide, crack 20 mm long
print("centre crack   %.1f MPa sqrt(m), G = %.2f N/mm" % (K / root_m, g_from_k(71e3, 0.33, K, plane_strain=False)))
K = k_surface_crack(stress=120, a=3, c=6, t=10, phi=[0, np.pi / 2])   # 3 mm deep, 12 mm long
print("surface crack  %.1f at the surface, %.1f at the deepest point" % tuple(K / root_m))
print("toughness      %.0f MPa sqrt(m) for G_c = 20 N/mm" % (k_from_g(71e3, 0.33, 20.0) / root_m))
# centre crack   21.4 MPa sqrt(m), G = 6.45 N/mm
# surface crack  8.8 at the surface, 11.0 at the deepest point
# toughness      40 MPa sqrt(m) for G_c = 20 N/mm
```

| Crack | Function | Accuracy and range |
|---|---|---|
| Middle of a plate | `k_centre_crack` | 0.1%, any length |
| One edge, two edges | `k_edge_crack`, `k_double_edge_crack` | 0.5% for `a/W <= 0.6`; about 0.7% |
| Surface, inside, corner (elliptical) | `k_surface_crack`, `k_embedded_crack`, `k_corner_crack` | about 5% (corner 6%) for `0.2 <= a/c <= 2` and depth up to 0.8 of the thickness |
| Circular, in a large body | `k_penny_crack` | exact |
| From a loaded hole | `k_loaded_hole_cracks` | only for cracks much longer than the hole radius |
| Along a pipe under pressure | `k_pipe_axial_crack` | approximation for thin walls |
| Test specimens | `k_compact_tension`, `k_bend_specimen`, `k_dcb` | formulas of the test standards; beam theory for the last |

- **Lengths:** `a` is half the length of a crack with two tips, and the full length or depth of a crack that starts at a surface. `W` is always the full width, `t` the full thickness.
- **Where is K largest?** At the deepest point for a shallow surface crack, at the surface for a half circle. Ask for both with `phi=[0, np.pi/2]`.
- **Outside its range** a function gives a `RuntimeWarning`. Impossible input, such as a crack longer than the plate is wide, is an error.
- **K and G:** `g_from_k` and `k_from_g` convert, for plane stress and plane strain.
- **Checks:** embedded and corner cracks are compared with the tables of NASA TM-83200, the plates with `fracture_parameters`. For two edge cracks a textbook formula turned out 1.5% too high at `a/W = 0.2`; the default is a better one, the other is `formula="polynomial"`.

**May K be used at all?** K describes the crack tip only if the yielded zone is small. `check_validity` compares the crack, the remaining width and the thickness with `2.5 (K / yield)^2`, the size rule of toughness tests:

```python
# Units: N, mm and MPa
from fea_engine.fracture_assessment import check_validity, k_edge_crack, plastic_zone

K = k_edge_crack(stress=180, a=10, W=100)                          # plate 100 mm wide, 8 mm thick, yield strength 330 MPa
v = check_validity(K, yield_strength=330, a=10, ligament=90, thickness=8)
print("K = %.0f, needed length %.1f mm, yielded zone %.1f mm, state: %s" % (K, v.needed, v.zone, v.state))
# K = 1196, needed length 32.9 mm, yielded zone 4.2 mm, state: between
```

This call gives two warnings: the crack is too short for K alone, and the plate is too thin for the toughness `K_Ic`. The first means that the material yields too much, and K alone can overestimate the strength. The second means that a toughness measured on this thickness is needed. The rule is strict; a part that fails it is not unsafe for that reason.

- `plastic_zone`: length of the yielded zone after Irwin or Dugdale; `plastic_zone_shape`: its shape after von Mises.
- `crack_opening`, `crack_opening_wide_plate`: opening at the tip (CTOD) in plane stress.
- `k_with_yielding`: K for the crack made longer by half the yielded zone, a first correction for moderate yielding.

**Is the cracked part safe?** A part can fail by fracture, by yielding of the section beside the crack, or by both together. `FailureDiagram` judges both at once. It places the part at a point with two coordinates:

- `L_r`: load divided by the load at which the cracked section yields.
- `K_r`: K divided by the toughness.

The part is safe if the point lies below the assessment curve.

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine.fracture_assessment import FailureDiagram, k_centre_crack, yield_centre_crack

W, toughness = 200, 60 * np.sqrt(1000)                             # aluminium sheet; 60 MPa sqrt(m), assumed for its thickness
k_unit = lambda a: k_centre_crack(1.0, a, W)                       # K for a stress of 1 MPa
yields = lambda a: yield_centre_crack(417, a, W)                   # stress at which the section beside the crack yields
d = FailureDiagram(yield_strength=417, ultimate_strength=496, E=71e3)

p = d.assess(K=200 * k_unit(10), load=200, yield_load=yields(10), toughness=toughness)      # 200 MPa, crack 20 mm long
print("L_r = %.2f, K_r = %.2f, safe: %s, load may grow by a factor %.2f" % (p.L_r, p.K_r, p.safe, p.load_factor))
print("failure at %.0f MPa; K alone gives %.0f, yielding alone %.0f" % (d.failure_load(k_unit, yields, 10, toughness), toughness / k_unit(10), yields(10)))
print("critical crack at 200 MPa: 2a = %.1f mm" % (2 * d.critical_crack(200, k_unit, yields, toughness, a_min=1, a_max=80)))
# L_r = 0.53, K_r = 0.59, safe: True, load may grow by a factor 1.44
# failure at 289 MPa; K alone gives 337, yielding alone 375
# critical crack at 200 MPa: 2a = 44.7 mm
```

In this example K alone overestimates the strength by 17%.

| Curve | Needs | Call |
|---|---|---|
| Option 1, BS 7910:2019 (default) | both strengths, `E` | `FailureDiagram(417, 496, E=71e3)` |
| Option 1, older form of R6 | both strengths | `FailureDiagram(417, 496, version="R6")` |
| Option 2 | stress-strain curve as well | `FailureDiagram(417, 496, E=71e3, curve=(strain, stress))` |

- **Which option?** Option 1 for most metals. For strongly hardening metals, such as austenitic steel, it can lie about 10% above option 2, which is the unsafe side: use option 2. For high-strength aluminium the older form allows clearly less near `L_r = 1` (0.57 instead of 0.73).
- **Mild steel with a yield plateau:** set `plateau=True`; the diagram then ends at `L_r = 1`.
- **Yield load:** `yield_centre_crack`, `yield_double_edge_crack`, `yield_edge_crack`, `yield_surface_crack` and `yield_bend_specimen`. They hold for plane stress and do not count on constraint. The one for the surface crack is an estimate.
- **K from a finite element model:** pass `K_I` of `fracture_parameters` and the load of that model to `assess`.
- **Residual and thermal stress:** see below. In welded parts they can decide the result.
- **Not included:** safety factors. Those on load, crack size and toughness are up to the user.
- **Picture:** `d.plot([p])` draws the curve and the points.
- **Checks:** published values of the curves, and the exact curve for a wide plate without hardening (Dugdale), which option 1 exceeds by at most 2%; 46 measured failure loads, see "Against measured failure loads" below.

**Residual and thermal stress.** Such stress balances itself inside the part. It does not help the section to yield, so `L_r` stays the same, but it loads the crack and adds to `K_r`. Give its K as `K_secondary`, here for a residual stress of 100 MPa in the middle of a weld:

```python
# Units: N, mm and MPa (continues the example above)
from fea_engine.fracture_assessment import k_from_stress

residual = lambda x: 100 * np.exp(-(x / 20) ** 2)                  # across the weld: 100 MPa in the middle, gone after about 40 mm
k_res = lambda a: k_from_stress(residual, a)
p = d.assess(200 * k_unit(10), 200, yields(10), toughness, K_secondary=k_res(10))
print("K_r = %.2f, of which residual stress %.2f and shift %.2f; load may grow by a factor %.2f" % (p.K_r, p.secondary, p.rho, p.load_factor))
print("failure at %.0f MPa" % d.failure_load(k_unit, yields, 10, toughness, k_res))
print("critical crack at 200 MPa: 2a = %.1f mm" % (2 * d.critical_crack(200, k_unit, yields, toughness, 1, 80, k_secondary=k_res)))
# K_r = 0.89, of which residual stress 0.26 and shift 0.04; load may grow by a factor 1.06
# failure at 212 MPa
# critical crack at 200 MPa: 2a = 22.3 mm
```

The reserve of 44% shrinks to 6%, and the critical crack to half its length.

- **K from a stress:** `k_from_stress` needs the stress in the part without the crack, for a centre crack or an edge crack in a wide plate. For a long crack in a narrow plate it is too low, which is the unsafe side:

| Crack | Length | Compared with finite elements |
|---|---|---|
| Centre | `2a` up to 0.1 `W` | within 1% |
| Centre | `2a` = 0.2 `W`, 0.4 `W` | 2 to 4% too low, 27% too low |
| Edge | `a` up to 0.025 `W` | within about 1% |
| Edge | `a` = 0.05 `W` | 2 to 3% too low |

- **Other shapes:** a finite element model with the temperature or the shrinkage strain, and `fracture_parameters(..., initial_strain=...)`.
- **Shift `rho`:** load and residual stress together are worse than the sum of their K values. The correction of R6 accounts for this; it fades near plastic collapse.
- **Warnings:** `chi` above 4 (very high residual stress; the result can be much too cautious) and residual stress without any load (the correction is not defined). Both need an analysis with plasticity.
- **Stress that closes the crack** is counted as zero, the cautious choice.

<a id="s-17p"></a>
## 🔁 Fatigue: how many load cycles does a crack last?

A crack grows a little with every load cycle, even if the part is far from failure. The module `crack_growth` adds up this growth from a first to a last crack length. **For teaching and research only.** Measured lives of equal specimens scatter, often by a factor of two or more.

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine.crack_growth import GrowthLaw, fatigue_life
from fea_engine.fracture_assessment import FailureDiagram, k_centre_crack, yield_centre_crack

W, root_m = 200, np.sqrt(1000)                                     # steel plate 200 mm wide, load between 0 and 100 MPa
k_unit = lambda a: k_centre_crack(1.0, a, W)
d = FailureDiagram(yield_strength=350, ultimate_strength=500, E=207e3)
a_end = d.critical_crack(100, k_unit, lambda a: yield_centre_crack(350, a, W), toughness=80 * root_m, a_min=5, a_max=95)

law = GrowthLaw(C=5.01e-12, m=3.1, units="m")                      # BS 4360 steel: C for m per cycle and MPa sqrt(m)
g = fatigue_life(law, lambda a: 100 * k_unit(a), a_first=5, a_last=a_end)
print("critical crack 2a = %.0f mm, life %.0f cycles" % (2 * a_end, g.life))
print("2a after half of the life: %.1f mm" % (2 * g.length_at(g.life / 2)))
small = fatigue_life(law, lambda a: 100 * k_unit(a), a_first=2.5, a_last=a_end)
print("first crack half as long: life %.0f cycles" % small.life)
# critical crack 2a = 129 mm, life 494659 cycles
# 2a after half of the life: 21.8 mm
# first crack half as long: life 826057 cycles
```

Most of the life passes while the crack is short. The first crack length therefore matters much more than the last one.

| Law (`kind`) | Describes | Needs |
|---|---|---|
| `"paris"` (default) | the middle range | `C`, `m`; optional `threshold`, `K_c` |
| `"forman"` | fast growth near failure, stress ratio | `C`, `m`, `K_c` |
| `"general"` | threshold, middle range and failure | `C`, `m`, `threshold`, `K_c`, three exponents `n` |
| `"mcevily"` | the same with fewer constants | `C`, `threshold`, `K_c` |

- **Units of `C`:** they must be stated, because a wrong unit changes the life many times over. `units="m"`: m per cycle and MPa√m. `units="mm"`: mm per cycle and MPa√m. `units="same"`: those of your K and crack length. `threshold` and `K_c` are always in the units of your K.
- **Each law has its own `C`.** The constant of one law does not fit another.
- **Stress ratio** `R` = smallest load / largest load: a law holds for the `R` at which it was measured. `closure="schijve"` or `"elber"` converts to other ratios; give the measured one as `R_data`. Both formulas come from tests on one aluminium alloy.
- **Residual stress** raises `R` but not the range of K. `R` may be a function of the crack length: `R = (K_min + K_res) / (K_max + K_res)`.
- **K from finite element models:** pass a table `(a, dK)` instead of a function.
- **No growth:** if the range of K is at or below the threshold, the life is infinite and `g.end` is `"threshold"`.
- **Inspection:** `g.length_at(cycles)` gives the crack length after a number of cycles.
- **Not included:** varying loads and overloads, very short cracks, and surface cracks that change their shape while they grow.
- **Checks:** the closed solution for a wide plate (420,428 cycles for half lengths of 5 to 25 mm at 100 MPa), and a separate fine summation. There is no comparison with measured lives.

### Complete examples

| Example | Shows | Result |
|---|---|---|
| [`plate_with_hole.py`](fea_engine/examples/cracked_parts/plate_with_hole.py) | from a finite element model to the life: K for all crack lengths from one mesh, diagram, critical crack, load cycles | cracks of 1 mm beside a hole last about 230,000 cycles and fail at 55 mm; K alone would allow 66 mm |
| [`measured_failure_loads.py`](fea_engine/examples/cracked_parts/measured_failure_loads.py) | prediction against 46 tests of NASA | see below |
| [`stable_tearing.py`](fea_engine/examples/cracked_parts/stable_tearing.py) | resistance curves against the 46 tests | see below |
| [`plastic_j_integral.py`](fea_engine/examples/cracked_parts/plastic_j_integral.py) | J with plasticity, notched bar in bending | see below |
| [`pressure_vessel.py`](fea_engine/examples/cracked_parts/pressure_vessel.py) | a case in which K alone is not valid | tolerable crack (half length) 5.9 mm instead of 8.7 mm; the package warns |

![Plate with a hole: load on the crack, assessment diagram and life](fea_engine/examples/cracked_parts/plate_with_hole.png)

### Against measured failure loads

NASA TN D-7173 (Hudson & Newman 1973) lists 46 tests on cracked plates of the aluminium alloys 7075-T6 and 7178-T6, 292 mm wide and 1.3 to 12.7 mm thick. For each alloy and thickness, the toughness is taken from one test and the failure stress of the others is predicted:

| Toughness from the test with | Method | Predicted / measured: mean | Range | More than 5% too high |
|---|---|---|---|---|
| the longest crack | K alone | 1.14 | 0.97 to 1.62 | 28 of 40 |
| the longest crack | diagram | 1.11 | 0.96 to 1.42 | 28 of 40 |
| the shortest crack | K alone | 0.84 | 0.62 to 1.06 | 1 of 40 |
| the shortest crack | diagram | 0.87 | 0.66 to 1.06 | 1 of 40 |

![Toughness over crack length, the tests in the diagram, and the error of the prediction](fea_engine/examples/cracked_parts/measured_failure_loads.png)

- **Take the toughness from a crack that is not longer than the one you assess.** The toughness of these sheets rises with the crack length, by up to 56%. A value from a long crack is unsafe for a short one, with K alone and with the diagram.
- **The diagram is better than K alone, but it does not remove this effect.** It accounts for yielding, not for the rise of the toughness. The usual reason for the rise is stable tearing before failure, which was not measured in these tests.
- **Not tested:** failure close to plastic collapse. These plates fail at 18 to 61% of their yield load.

### Stable tearing

A crack in a thin sheet of a tough metal grows for a while under rising load before the part breaks. The resistance curve `K_R(da)` gives the toughness after the growth `da`. The part fails where the curve of the applied K touches it. `tearing_instability` finds this point:

```python
from fea_engine.fracture_assessment import k_centre_crack, tearing_instability

k_unit = lambda a: k_centre_crack(1.0, a, 300)          # half crack length in mm, plate 300 mm wide
resistance = lambda da: 900 + 400 * da ** 0.3           # MPa sqrt(mm), growth per tip in mm
r = tearing_instability(k_unit, 20, resistance, da_max=40)
print("growth starts at %.0f MPa; failure at %.0f MPa after %.1f mm" % (r.initiation_load, r.load, r.crack_extension))
```

- **With yielding:** give `diagram=` (a `FailureDiagram`) and `yield_load=`.
- **Check `r.reached`.** If it is False, the curve given is too short and the load is only a lower bound.
- **Tearing modulus:** `tearing_modulus(resistance, da, flow_stress)` for the material, `tearing_modulus_yielded(length, width)` = 2 L / W for a yielded centre-cracked plate with held ends.
- **Not included:** displacement control, and resistance curves in J.

**The 46 tests again** ([`stable_tearing.py`](fea_engine/examples/cracked_parts/stable_tearing.py)). A curve `C da^n` is fitted to two tests of each sheet, and the other tests are predicted:

| Fitted to the cracks | Sheets fitted | Resistance curve, rms error | Power law for the toughness, same two tests | One toughness (shortest / longest) |
|---|---|---|---|---|
| shortest and longest | 5 of 6 | 4.9% | 5.8% | 16.6% / 12.7% |
| shortest and middle | 5 of 6 | 5.9% | 10.9% | 17.7% / 12.1% |
| two shortest | 3 of 6 | 15.2% | 25.2% | 13.4% / 10.0% |

![Resistance curve and applied K, measured and predicted failure stresses, errors](fea_engine/examples/cracked_parts/stable_tearing.png)

- A resistance curve explains the rise of the toughness with the crack length, and predicts better than a plain power law through the same data.
- **Do not extrapolate from two short cracks.** The error is then larger than with one toughness, and the predictions are on the unsafe side.
- It is more often unsafe by more than 5% than the power law when fitted to the shortest and longest crack (9 tests against 1).
- **The curves are not measured.** The report gives no crack growth. The fitted curves predict up to 21 mm of growth per tip; this is unchecked.

### J with plasticity

When the zone that yields is no longer small, `K` from linear elasticity underestimates the load on the crack. `j_integral_plastic` takes J from a plastic finite element solution:

```python
from fea_engine.fracture import j_integral_plastic

# s: a solved ViscoplasticStructure (plane strain or plane stress), K = 0 in its material
r = j_integral_plastic(s, tip=(25.0, 0.0), radii=[(5, 9), (9, 14), (14, 20)], half=True)
print(r.J, r.spread, r.plastic_radius)
```

- **What it computes:** the domain integral with the total work density, elastic energy plus plastic work.
- **Valid for:** load that only grows and stays nearly proportional. **Not for** unloading or a growing crack.
- **Materials:** rate independent, isotropic hardening (`sigma_y, H, Q, b` or a curve), or elastic.
- **Check `r.spread`**, the difference between the rings.

[`plastic_j_integral.py`](fea_engine/examples/cracked_parts/plastic_j_integral.py) bends a deeply notched bar and compares J from the field with J from the moment and rotation, as a test would measure it:

![J over moment: field, moment-rotation record and linear elasticity](fea_engine/examples/cracked_parts/plastic_j_integral.png)

| Check | Agreement |
|---|---|
| elastic case against `fracture_parameters` | 0.2% |
| change of energy with crack length | 1% |
| bending, against moment and rotation | 1% (linear elasticity is 24% low at the largest load) |

<a id="s-17o"></a>
## 🕸️ Which mesh for which crack?

| Crack | Mesh | In the package |
|---|---|---|
| Given crack, K or J wanted | Rings around the tip, any mesh elsewhere, quadratic elements | `crack_tip_rings`, then `to_quadratic_mesh` |
| Runs along a known interface (delamination) | Regular mesh along the interface | delamination models, `graded_x` |
| Path not known (phase field) | At least 4 elements per `ell` near the crack; refined while the crack grows | `phase_field_run_adaptive` |

**Rings around a given crack tip.** The function replaces the elements near the tip and leaves the rest as it is:

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine import (FESystem, Material, D_plane_stress, crack_tip_rings, fracture_parameters, slit_rectangle_mesh, to_quadratic_mesh)
from fea_engine.elements import Quad8PlaneStress
from fea_engine.mesh import Mesh
from fea_engine.fracture_assessment import k_edge_crack

mat = Material(E=70e3, nu=0.33, rho=2.7e-9)
nodes, elements, tips = slit_rectangle_mesh(0, 50, -75, 75, 10, 30, (0, 20))           # plate 50 mm wide, edge crack 20 mm, elements of 5 mm
for rings in (False, True):
    x, e = nodes, elements
    if rings:
        x, e, kept = crack_tip_rings(x, e, tips[0], radius=12)                           # elements within 12 mm of the tip become rings
    x, e = to_quadratic_mesh(x, e)
    s = FESystem(Mesh(nodes=x, elements=e, dim=2), Quad8PlaneStress(), thickness=1.0)
    s.assemble_stiffness(D_plane_stress(mat), thickness=1.0)
    top, bottom = (np.flatnonzero(np.isclose(x[:, 1], y)) for y in (75, -75))
    for side, sign in ((top, 1), (bottom, -1)):
        side = side[np.argsort(x[side, 0])]
        for k in range(0, len(side) - 2, 2):                                              # 100 MPa on both ends
            s.F[2 * side[k:k + 3] + 1] += sign * 100 * 5 * np.array([1, 4, 1]) / 6
    corner, other = bottom[x[bottom, 0].argmin()], bottom[x[bottom, 0].argmax()]
    s.fix_dofs([corner], [0, 1]); s.fix_dofs([other], [1])
    K = fracture_parameters(x, e, s.solve_static(), np.array(tips[0]), E=70e3, nu=0.33, r_inner=4, r_outer=10).K_I
    print("rings" if rings else "plain", "%d unknowns, K = %.0f, formula %.0f MPa sqrt(mm), difference %.2f%%" % (s.n_dof, K, k_edge_crack(100, 20, 50), 100 * (K / k_edge_crack(100, 20, 50) - 1)))
# plain 1978 unknowns, K = 1603, formula 1669 MPa sqrt(mm), difference -3.97%
# rings 2590 unknowns, K = 1667, formula 1669 MPa sqrt(mm), difference -0.13%
```

Error of K for a centre crack whose exact K is known (half a plate, crack 0.4 of its width):

| Mesh | Unknowns | Error of K |
|---|---|---|
| Linear triangles, equal size | 1,287 | -4.3% |
| Linear quadrilaterals, equal size | 1,287 | -1.7% |
| Quadratic quadrilaterals, equal size | 3,775 | -1.1% |
| The same with nodes moved at random | 3,775 | -1.1% |
| Quadratic quadrilaterals, half the size | 14,751 | -0.4% |
| Rings, quadratic | about 4,000 | -0.1% |

- The rings matter, a regular mesh alone does not. Linear triangles are not suited for K.
- Special quarter-point elements at the tip were tried too. They bring little once the rings get finer towards the tip.
- `radius`: one to three element sizes. Choose `r_outer` of `fracture_parameters` not larger than `radius`, and `r_inner` larger than the first ring.
- The crack must be a slit and straight within `radius`. For a second tip call the function again.

**Cracks that find their own path.** The phase field needs small elements only where the crack runs. `phase_field_run_adaptive` refines the mesh there and repeats the load step:

```python
# Units: kN and mm
import numpy as np
from fea_engine import PhaseFieldFE, phase_field_run_adaptive, quads_to_tris, slit_rectangle_mesh

nodes, quads, _ = slit_rectangle_mesh(0, 1, 0, 1, 10, 10, (0, 0.5))                       # coarse: elements of 0.1 mm
m = PhaseFieldFE(*quads_to_tris(nodes, quads), 210.0, 0.3, 2.7e-3, 0.06, model="AT2", split="spectral")

def supports(x):                                                                          # called again for every new mesh
    bottom, top = np.flatnonzero(x[:, 1] < 1e-9), np.flatnonzero(x[:, 1] > 1 - 1e-9)
    held = np.r_[2 * bottom, 2 * bottom + 1, 2 * top]
    return held, np.zeros(len(held)), 2 * top + 1, np.ones(len(top))

m, r = phase_field_run_adaptive(m, supports, np.r_[0.002, 0.004, np.arange(0.0045, 0.0076, 0.0005)], h_target=0.03, seeds=[(0.5, 0.5)])
print("peak %.3f kN per mm, %d elements at the start, %d at the end" % (r["force"].max(), r["n_elements"][0], r["n_elements"][-1]))
# peak 0.586 kN per mm, 1016 elements at the start, 2336 at the end
```

A notched plate pulled until it breaks, `ell` = 0.03 mm, AT2, same smallest elements:

| Mesh | Elements at the end | Time | Peak load |
|---|---|---|---|
| Fine everywhere | 18,432 | 299 s | 0.660 kN |
| Adaptive, damage above 0.05 | 15,512 | 466 s | 0.659 kN |
| Adaptive, damage above 0.3 (default for AT2) | 5,262 | 103 s | 0.664 kN |

- With AT2 loaded material is slightly damaged everywhere. A low `d_threshold` then refines the whole plate and is slower than a fine mesh. A warning tells you when more than half of the coarse mesh has been refined.
- 2-D, triangles. Refined regions are not made coarse again behind the crack.

**How far does the mesh steer the crack?** An edge crack under tension and shear, `ell` = 0.04, expected turn 16.4 or 35.4 degrees at the tip (largest hoop stress):

| Expected | Elements per `ell` | Regular quadrilaterals | Nodes moved at random | Random triangles |
|---|---|---|---|---|
| 16.4 | 2 | 4 | 25 | 5 |
| 16.4 | 4 | 13 | 19, 17, 12 | 10, 10, 19 |
| 16.4 | 6 | 12 | 14 | - |
| 35.4 | 2 | 44 | 35 | 24 |
| 35.4 | 4 | 37 | 38 | 37 |
| 35.4 | 6 | 37 | 36 | - |

- Two elements per `ell` are not enough for the direction, whatever the mesh.
- An irregular mesh is no cure. It replaces a steady pull by scatter: three random meshes gave three directions.
- Where 5.7 degrees were expected, almost all runs stayed within 2 degrees of straight. The reason is not known.
- So run the analysis a second time on another mesh and compare the paths. In 3-D, `shifted_nodes` helped clearly.

<a id="s-17c"></a>
## 🪓 Phase-field delamination: DCB, ENF and MMB

`fea_engine.phase_field_delamination` grows a crack along a weak interface between two tougher arms and compares the load with
linear elastic fracture mechanics (LEFM). The reference uses the elastic stiffness of the same mesh family with a sharp slit. Units below are mm and kN.

### A mode I run (DCB)

Checked output, about 90 s on one CPU core:

```python
# Units: mm and kN
import numpy as np
from fea_engine.phase_field_delamination import run_delamination, apparent_toughness

case = dict(a0=15.0, L=30.0, h=1.5, G_Ic=2.8e-4, model="AT1", split="amor",
            ell=0.22, ell_over_dy=5, window=(1.5, 6.0),      # element size ell/5 where the crack grows
            band=1, bulk_factor=10,                          # interface: |y| <= ell, arms 10x tougher
            effective_gc="williams", gc_strip=True,          # mode I band correction ("mode2" for ENF)
            row_bias=0.01, irreversibility="bound")
rec, curves, m = run_delamination("dcb", n_steps=16, amp_max_over_c=1.6, n_fine=9, refine_near=(0.8, 1.2),
                                  solver="monolithic", tol_res=1e-6, **case)
r = rec.results
print(r["failed"], r["peak_force_over_lefm"], r["peak_amp_over_lefm"], r["final_crack_length"])
g = apparent_toughness(curves, "dcb", a_span=5.5, a_step=0.5, **case)["G_ratio"]
print(np.round(np.c_[curves["amp"]/r["lefm"]["amp_c"],g],3)[-6:])
# failed, peak load / LEFM, amplitude at the peak / LEFM, final crack front (mm)
# False 0.854 0.900 18.9
# amplitude / LEFM and realised toughness / G_Ic (from the load curve)
# 1.2 -> 0.788   1.3 -> 0.796   1.4 -> 0.804   1.5 -> 0.819   1.6 -> 0.816
```

The peak depends on the load steps: 4% steps instead of 10% give 0.88 at 1.00. 

For an ENF, pass `"enf"` and change these settings (`L` is then the half span, default 50):

```python
case.update(a0=37.0, window=(1.5, 8.0), effective_gc="mode2"); case.pop("L")
rec, curves, m = run_delamination("enf", n_steps=5, amp_max_over_c=0.96, n_fine=5, refine_near=(0.8, 0.96),
                                  solver="monolithic", tol_res=1e-6, **case)
g = apparent_toughness(curves, "enf", a_span=7.5, a_step=0.5, **case)["G_ratio"]
# peak load / LEFM 0.793 at 0.84; toughness / G_Ic 0.692 at 0.84 and 0.719 at 0.88; about 8 minutes
```

- Keep `a0` above about 0.69 `L`. The ENF example uses `a0=37.0` on a half-span `L=50`, which is 0.74 `L`. Below about 0.69 `L`, crack growth is unstable under displacement control.
- Stop at about 1.0 times the LEFM amplitude. The crack grows fast, and results beyond the fine window or near the load point are not meaningful.
- `apparent_toughness` returns NaN once the effective crack length leaves the range set by `a_span`.

### Choosing the settings

| Setting | Use | Why |
|---|---|---|
| `ell` | as small as you can afford; see the table below | the diffuse crack softens the inner faces of the arms, so they act too thin |
| `ell_over_dy` | 5 (element size `ell/5`) | coarser meshes raise the dissipated energy |
| `window=(left, right)` | cover the whole expected growth, in mm from the tip | `grade`/`grade_x` refine only the initial tip; growth on them is not resolved |
| `band` | 1 | with `band=3` the ENF crack left the interface and cut the arm; Fear & Harvey (2026) report this for `2*band` of about 2.5 and above |
| `bulk_factor` | 10; 50 for the MMB | with 10 and `ell=0.5` the MMB arm broke in bending |
| `effective_gc` | `"williams"` for mode I, `"mode2"` for mode II, with `gc_strip=True` | without it a DCB dissipates 1.45 to 1.65 times `G_Ic` |
| `gc_offset_rows` | 1 for the MMB, 0 (default) for DCB and ENF | a mixed-mode crack runs one element row off the band centre; without this it dissipates 5 to 8% too much, with it 0.99 to 1.00 times `G_Ic` for `G_II/G` from 0.17 to 0.85. Use with `effective_gc="williams"`, `gc_strip=True` |
| `model` | `"AT1"`, or `"AT2"` | AT1 is about 0.02 closer to LEFM at the same cost and is elastic before growth |
| `split` | `"amor"` | the corrections are derived for it |
| `solver` | `"monolithic"` with `irreversibility="bound"` | far faster than `"bfgs"` or `"staggered"` once the crack grows |
| `row_bias` | 0.01 | otherwise the Newton solver can settle on a higher-energy crack two elements wide |
| `patch`, `mouth_patch` | 0 (default) | a wide rigid patch clamps the rotation and changes the specimen |
| `contact` | default (on for ENF/MMB) | without it the arms pass through each other |
| `GIIc_ratio` | leave unset, unless the material's `G_IIc` really differs | it can hide an `ell` that is too large; staggered solver only |

### How small must `ell` be?

Measured with arm thickness `h = 1.5` mm and the settings above. The energy dissipated per mm of crack was 0.97 to 1.03 times `G_Ic` in every DCB and ENF run
where it could be measured. The load curve converges much more slowly:

| `ell` (mm) | `h / ell` | DCB, AT1 / AT2 | ENF, AT1 / AT2 |
|---|---|---|---|
| 0.33 | 4.5 | 0.72 / 0.70 | 0.63 / 0.61 |
| 0.22 | 6.8 | 0.80 / 0.78 | 0.72 / 0.70 |
| 0.15 | 10 | 0.85 / 0.83 | 0.78 / 0.76 |
| 0.10 | 15 | 0.89 / 0.87 | not run / 0.82 |

Values are the toughness inferred from the load curve, divided by `G_Ic`. ENF values rest on one to three growth steps each.

> [!WARNING]
> These load curves are not converged. The trend is consistent with LEFM as `ell` goes to 0, but that limit has not been shown.
> For delamination loads on a known interface use the sharp-interface model below.

### Sharp-interface model: use this for load curves

`fea_engine.phase_field_sharp_interface` softens only a one-element-thick interface layer. A separate phase field spreads over `ell` and carries
the fracture energy without softening the arms, so no band correction is needed (after Qin & Feng 2026, arXiv:2604.10623).

```python
# Units: mm and kN
import numpy as np
from fea_engine.phase_field_sharp_interface import run_sharp_delamination

amps = np.r_[0.5, 0.8, 0.96, np.arange(1.0, 1.21, 0.04)]          # multiples of the LEFM critical amplitude
c, model, table = run_sharp_delamination("mmb", amps, L=50.0, h=1.5, a0=37.0, ratio=1.0,
                                         G_int=2.8e-4, sigma_c=0.1, ell=0.33, window=(1.5, 8.0))
print(c["failed"], c["force"].max().round(3), c["amp"][c["force"].argmax()].round(2))
print(np.c_[c["amp"], c["front"], c["G_ratio"]].round(3)[-3:])
# failed, peak load / LEFM, amplitude at the peak:  False 0.96 1.04
# amplitude, crack front (mm), toughness / G_int:   1.12 39.52 1.010 | 1.16 40.82 1.012 | 1.20 42.12 1.012   (about 3 minutes; much less with ell_over_h=5)
```

| `ell = 0.33` mm | AT2 with band correction | Sharp interface (`sigma_c` = 100 MPa) |
|---|---|---|
| DCB, toughness from the load curve / `G` | 0.70 | 1.05 |
| ENF | 0.61 | 1.02 |
| MMB, `G_II/G` about 0.2 / 0.5 / 0.8 | not measured this way | 1.05 / 1.03 / 1.02 |

The tables in this part were made with 5 elements per `ell`. The default is now 12, which gives 1.01 for the DCB and 1.01 for the MMB run above.

![Stiffness left around a crack and load curves: sharp interface against AT2](fea_engine/examples/gallery/fea_12_delamination.png)

*Script: `fea_engine/examples/gallery/fea_12_delamination.py`. AT2 softens the arms next to the crack, so its load is too low; the sharp-interface model softens one element layer.*

- The remaining excess comes from the element size, not from `ell`: for the DCB it is about 5% at 0.066 mm, 3% at 0.044 mm and 2% at 0.033 mm.
- `sigma_c` and `tau_c` set the length of the cohesive zone. Between 60 and 200 MPa the DCB toughness hardly changes (1.04 to 1.05), but the peak load does (0.90 to 0.97 of LEFM).
- Limits: the crack stays on the interface, the arms are elastic, and contact is frictionless.

**Different toughness in mode I and mode II.** Pass `G_int` as `G_Ic` and add `G_IIc`. Without `eta` the interface follows the linear law
`G_I/G_Ic + G_II/G_IIc = 1`; with `eta` it follows Benzeggagh-Kenane (B-K). The mode ratio is found at each point from the work done in opening and sliding.
Compute the energy your material needs with `mixed_toughness(mix, G_Ic, G_IIc, eta)`.

| MMB, `G_Ic` = 0.28, `G_IIc` = 0.79 N/mm, `ell = 0.33` mm | `G_II/G` 0.21-0.29 | 0.52-0.62 | 0.82-0.86 |
|---|---|---|---|
| Linear law: toughness from the load curve / expected | 1.04 | 1.02 | 1.01 |
| B-K, `eta = 2`: toughness from the load curve / expected | 1.06 | 1.04 | 0.99 |

- Prefer the linear law unless you have a measured `eta`: its parameters are constant, so it is faster and more robust. For this material the two laws differ by at most about 7%.
- With `G_IIc / G_Ic = 5` the linear law gave 1.02 (`G_II/G` about 0.55). The B-K run became too slow to reach steady growth.
- This extension is not in the paper.

### Comparing with experiments

`DelaminationSpecimen` models a real test: orthotropic arms, full specimen width, and an MMB loaded through its lever. Units here are N, mm and MPa.

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine import DelaminationSpecimen, RCurve

mat = dict(E11=122700., E33=10100., G13=5500., nu12=.25, nu13=.25, nu23=.45, G_Ic=0.969, G_IIc=1.719, sigma_c=80., tau_c=100.,
           width=25.4, arm_thickness=1.56, length=102., half_span=51.)
s = DelaminationSpecimen("enf", mat, a0=39.3)
r = s.run(np.arange(0.5, 4.0, 0.1), stop_drop=0.97)
print(r["P"].max())                       # 654 N; measured 734 N (AS4/PEEK, NASA/TM-2002-211737)
```

If the toughness rises as the crack grows, pass `RCurve(G0, G1, length)` instead of a number. `RCurve.fit` takes it from DCB data.

The example `fea_engine/examples/delamination_validation/` compares the model with two published data sets:

| Data | Inputs | Result |
|---|---|---|
| AS4/PEEK, 5 tests | published values, linear softening and B-K law | errors in peak load -1% to -6%; mean 3.1% |
| AS4/PEEK, 5 tests | the same with the default long-tail law (`p=1.5`) | errors -1% to -11%; mean 7.3% |
| Carbon/epoxy fabric, 12 tests | constant onset toughness | peaks 16 to 35% low |
| Carbon/epoxy fabric, 12 tests | mode I toughness rising with growth, fitted to the DCB only | DCB peak 12% low and right on average during growth; MMB peak still 30 to 32% low |

![Carbon/epoxy fabric: model against measured curves](fea_engine/examples/delamination_validation/carbon_epoxy_validation.png)

Three things are easy to overlook:

- **Shape of the softening law.** Strength and toughness do not fix the peak load. The default `p=1.5` has a long tail; `p=1` is linear softening, the law behind many published cohesive
  strengths. Use the law that belongs to your strength data. On AS4/PEEK, linear softening raises the peaks by 1 to 10%.
- **Element size.** The default is `ell_over_h=12`. A value of 5 is about six times faster and fine for a first look, but peak loads come out up to 2% too high with `p=1.5` and up to 4% with `p=1`.
- **Lever weight.** Pass `lever_weight=(weight, c_g)` for an MMB. It loads the specimen but is not in the measured load; here 8.2 N lowers the predicted peaks by 1 to 2%.

The model has no mechanism for sudden crack jumps (stick-slip), so it cannot reach the highest measured peaks of the fabric. A version with tough strips at the weft spacing was tried and not adopted; see the validation example.

### Limits of the AT1/AT2 band model

- The mixed-mode setting (`gc_offset_rows=1`) was checked only for `G_Ic = G_IIc`, `nu = 0`, `bulk_factor=50`, `band=1` and elements of `ell/5`. With a different band or mesh, check which element row breaks (d near 1) before using it.
- The AT1 correction is derived in this package, not taken from a paper. The AT2 mode II correction reproduces Table 7 of Fear & Harvey (2026) within 1.6% at a toughness ratio of 10 and 4.5% at 3.
- `equiv="mises"` with `rho_c` is implemented but not calibrated for mode II.
- `kind="mmb"` prescribes a displacement ratio. It is not the lever-loaded test of ASTM D6671.

<a id="s-17d"></a>
## 🪵 Cracks inside a ply: anisotropic phase field

A unidirectional ply is stiffer along its fibres and tougher across them, so a crack tends to turn along the fibres. `PhaseFieldFE` takes both effects:

- `C`: orthotropic stiffness, from `orthotropic_stiffness(...)`. It replaces `E` and `nu`. Use it with `split="he"` (He & Shao 2019), which separates tension from compression for any stiffness, or `split="none"`.
- `A`: direction of the toughness, from `fibre_tensor(angle, ratio)`. A crack along the fibres costs `Gc`, one across them `ratio * Gc`.

```python
# Units: kN and mm
import numpy as np
from fea_engine import PhaseFieldFE, phase_field_run_displacement_control, fibre_tensor, orthotropic_stiffness
from fea_engine.fracture import slit_rectangle_mesh

angle = 30                                                       # fibres, degrees from x; units kN, mm
C = orthotropic_stiffness(E1=136, E2=9, E3=9, G12=4.5, nu12=.28, nu13=.28, nu23=.43, angle=angle)
A = fibre_tensor(angle, ratio=3)                                 # 3 times tougher across the fibres than along them
nodes, elems, _ = slit_rectangle_mesh(0, 1, 0, 1, 40, 40, (0, 0.5))
m = PhaseFieldFE(nodes, elems, E=136, nu=0.3, Gc=1.5e-4, ell=0.05, split="he", C=C, A=A, irreversibility="bound")
bottom, top = np.flatnonzero(nodes[:, 1] < 1e-9), np.flatnonzero(nodes[:, 1] > 1 - 1e-9)
r = phase_field_run_displacement_control(m, np.r_[2 * bottom, 2 * bottom + 1], 2 * top + 1, np.ones(len(top)), np.linspace(0, 0.009, 19)[1:])
crack = nodes[(m.d > 0.95) & (nodes[:, 0] > 0.55)]
print(r["force"].max().round(5), np.degrees(np.arctan(np.polyfit(*crack.T, 1)[0])).round(1))
# peak load 0.03412 kN per mm thickness, crack at 25.0 degrees       (about 30 seconds)
```

**How well does the crack follow the theory?** Isotropic stiffness, edge crack in mode I, only the toughness depends on direction (`fea_engine/examples/phase_field_checks/fibre_kink.py`, `ell = 0.02`):

| Fibres, toughness ratio | Kink angle, phase field | Griffith theory | Load at the kink / isotropic, phase field | Theory |
|---|---|---|---|---|
| isotropic | 0 deg | 0 deg | 1.00 | 1.00 |
| 30 deg, 1.5 | 14 | 16 | 1.10 | 1.04 |
| 30 deg, 2 | 19 | 22 | 1.20 | 1.05 |
| 30 deg, 3 | 26 | 27 | 1.32 | 1.06 |
| 45 deg, 2 | 28 | 32 | 1.20 | 1.12 |
| 60 deg, 2 | 36 | 40 | 1.22 | 1.22 |
| 60 deg, 3 | 47 | 52 | 1.37 | 1.28 |

![Cracks turning towards the fibres](fea_engine/examples/phase_field_checks/fibre_kink.png)

- The kink angles are 1 to 5 degrees below the theory. They came closer when `ell` was reduced and the crack was longer, but a fully converged run was not made.
- The load at the kink is up to 25% above the theory, most for a strong toughness ratio. Do not use it as a prediction of the kink load.
- A crack does not follow the fibres exactly: this toughness law varies smoothly with direction. For 30 degrees and ratio 3 even the theory gives 27 degrees.
- Not available with `C`: PF-CZM, `GIIc_ratio`, and the splits `amor`, `spectral` and `stress`. `A` works with all models and splits.
- 2-D only, and not yet compared with experiments on composites.

<a id="s-17m"></a>
## 🧵 Matrix and fibres that crack on their own

`PhaseFieldFE` has one damage field: where it is broken, nothing is left. In a composite the matrix often cracks first while the fibres still hold the crack together. `MultiPhaseFieldFE` gives every constituent its own damage field (Singh & Pal 2021). They share the displacements, and their energies add up with the volume fractions. The bridging is then a result. `RCurve` in the delamination models prescribes it instead.

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine import Constituent, MultiPhaseFieldFE
from fea_engine.fracture import slit_rectangle_mesh

nodes, elems, _ = slit_rectangle_mesh(0, 1, 0, 1, 30, 30, (0, 0.3))                       # notch 0.3 mm deep
matrix = Constituent(0.6, Gc=0.05, ell=0.05, E=30e3, nu=0.3, name="matrix")
fibres = Constituent(0.4, Gc=0.5, ell=0.05, E=3e3, nu=0.3, name="fibres")                 # soft and tough
m = MultiPhaseFieldFE(nodes, elems, [matrix, fibres])
bottom, top = np.flatnonzero(nodes[:, 1] < 1e-9), np.flatnonzero(nodes[:, 1] > 1 - 1e-9)
held = np.r_[2 * bottom, 2 * bottom + 1, 2 * top, 2 * top + 1]
for u in np.r_[0.001, np.arange(0.002, 0.0121, 0.0005)]:
    info = m.step(held, np.r_[np.zeros(2 * len(bottom) + len(top)), np.full(len(top), u)])
    if round(1e4 * u) % 20 == 0:
        print("%.3f mm  %5.1f N/mm  crack in matrix %.2f, fibres %.2f" % (u, info["reaction"][2 * top + 1].sum(), *m.crack_front()))
# 0.002 mm   27.5 N/mm  crack in matrix nan, fibres nan             nan: no crack in this constituent yet
# 0.004 mm   23.9 N/mm  crack in matrix 0.33, fibres nan
# 0.006 mm   21.0 N/mm  crack in matrix 1.00, fibres nan              matrix broken through, fibres carry the load
# 0.012 mm   18.0 N/mm  crack in matrix 1.00, fibres nan              (about 30 seconds)
```

- **Plies:** give `C` (from `orthotropic_stiffness`) and `A` (from `fibre_tensor`) as lists with one matrix per direction, and `region=` with the number of the direction for every element.
- **Stiffness across the fibres:** all constituents have the same strain, which makes a ply too stiff across the fibres. If you know the stiffness of the ply, use `remaining_stiffness(C_ply, [(fraction, E, nu)])` for the fibres. Matrix and fibres together then have the stiffness of the ply.
- **Results:** `m.d` (one row per constituent), `m.fracture_energy()`, `m.elastic_energy()`, `m.crack_surface()` and `m.crack_front()`. The difference between two crack fronts is the length of the bridged zone.
- **Check:** `mixture_response` gives the closed-form stress and damage of a uniformly strained bar.

**Notched laminates of the paper** (`fea_engine/examples/multi_phase_field/notched_laminates.py`, one to two hours each, 0.005 mm elements). The values of the paper are read off its Figure 12:

| Fibres | Peak stress | Paper | Stress at 0.75% strain | Paper | Plate broken at | Paper |
|---|---|---|---|---|---|---|
| 0/90 | 88 MPa | 87 | 68 MPa | 70 | 1.2% | 1.2% |
| 30/-30 | 82 MPa | 84 | 59 MPa | 63 | 0.85% | 1.05% |
| 60/-60 | 94 MPa | 96 | 80 MPa | 81 | 1.05% | 1.1% |

![Notched laminates: stress, bridged zone and damage in matrix and fibres](fea_engine/examples/multi_phase_field/notched_laminates.png)

- The 30/-30 plate breaks earlier than in the paper. The energy split and the mesh differ; which of them is the reason was not examined.
- With elements half as large the 0/90 plate has a peak of 86 MPa and 70 MPa at 0.6% strain instead of 88 and 71 MPa.
- `ell` sets the strength of a constituent and with it when it cracks and how far the bridging reaches. It has to be calibrated, like the toughness.
- The fibres take more energy than their toughness times the crack length, because large parts of them are slightly damaged while they bridge.
- Keep the default tolerances. A crack that runs through the plate needs hundreds of alternations with small changes. With `tol_d=5e-4` the crack in the 0/90 plate stopped half-way, and the stress was 80 instead of 71 MPa. If `max_iter` is reached, continue with `step(..., start=info)`.
- 2-D only. Fibres do not slide or pull out. Not compared with measurements.

<a id="s-17e"></a>
## 🧩 Homogenization: effective stiffness from a unit cell

`fea_engine.homogenization` computes the stiffness of a material with a repeating microstructure, for example a ply from its fibres and epoxy. A fibre cross-section meshed in 2-D gives the complete
3-D stiffness, because the material does not change along the fibres.

```python
# Units: GPa
from fea_engine import Material, UnitCell, engineering_constants, fibre_cell_mesh, orthotropic_solid, orthotropic_stiffness

epoxy = Material(E=3.35, nu=0.35)                                        # GPa
carbon = orthotropic_solid(E1=229, E2=18.4, E3=18.4, G12=16.6, G13=16.6, G23=7.02, nu12=.239, nu13=.239, nu23=.311, axis="z")
mesh, phase = fibre_cell_mesh(0.59, "hexagonal")                         # 59% fibres along z
cell = UnitCell(mesh, [epoxy, carbon], phase)
c = engineering_constants(cell.solve(), axis="z")
print({k: round(float(c[k]), 2) for k in ("E1", "E2", "G12", "G23", "nu12", "nu23")})
# {'E1': 136.5, 'E2': 8.3, 'G12': 3.81, 'G23': 2.91, 'nu12': 0.28, 'nu23': 0.43}

local = cell.fields(stress=[1, 0, 0, 0, 0, 0])["stress"]                 # stress in every element for 1 GPa across the fibres
C = orthotropic_stiffness(c["E1"], c["E2"], c["E3"], c["G12"], c["nu12"], c["nu13"], c["nu23"], angle=30)   # for PhaseFieldFE(C=...)
```

| `UnitCell(...).solve(bc)` | Meaning |
|---|---|
| `"periodic"` (default) | exact for a repeating material; opposite sides need matching nodes |
| `"displacement"` | uniform displacement on the boundary, upper bound for a sample |
| `"traction"` | uniform traction on the boundary, lower bound for a sample; no holes |

- **Other cells:** any 2-D or 3-D box mesh (Tri3/6, Quad4/8, Tet4/10, Hex8/20) with one phase number per element. Leave holes unmeshed. `kind="plane stress"` gives the 3x3 stiffness of a thin sheet.
- **Component order:** `xx, yy, zz, xy, yz, zx`, engineering shear strain.
- **Closed forms:** `laminate_stiffness` (exact for layers), `voigt_reuss`, `hashin_shtrikman`.

![Unit cell, ply stiffness and published check](fea_engine/examples/gallery/fea_13_homogenization.png)

| Check | Result |
|---|---|
| Layered cells, 2-D and 3-D, against the exact laminate | equal to rounding |
| Sheet with a square array of holes, 8 hole sizes, against published boundary-element values (Qin 2018) | within 0.0003; one published entry (hole radius 0.4) is off by 0.002 and disagrees with the finite-element value of the same table |
| Hexagonal fibre packing | transversely isotropic, as it must be |

**Against measured plies**, nominal fibre and epoxy data (not those of the test plates; mostly the [World-Wide Failure Exercise values listed by Autodesk](https://help.autodesk.com/cloudhelp/2019/ENU/ACMPAN/files/GUID-A2495083-07A8-44B4-9F19-F80E0BFC96F4.htm)), hexagonal packing:

| Ply | E1 (GPa), predicted / measured | E2 | G12 | nu12 |
|---|---|---|---|---|
| HTS45/LY556, 59% fibres | 136 / 136 | 8.3 / 7.7 | 3.8 / 3.75 | 0.28 / 0.28 |
| AS4/3501-6, 60% fibres | 137 / 126 | 9.7 / 11 | 4.6 / 6.6 | 0.28 / 0.28 |

The first ply was measured by Bru et al. (2016); the AS4/3501-6 values come from secondary sources that cite Soden et al. (1998), not from the paper itself. The first ply agrees well, the second does not in shear (-30%). The fibre properties across the fibre direction are hard to measure and are only typical values here, so do not expect better than
about 10 to 30% for `E2` and `G12` without data for your own fibre and epoxy. Square packing gives 4 to 11% higher `E2` and `G12`.

Limits: linear elastic, perfect bonding, rectangular cells. Random fibre packings are available (`fibre_cell_mesh(..., packing="random")`); fibres at places you choose, for example read from a micrograph, with `centres=` (one `(x, y)` per fibre as fractions of the side of the square cell). For a ply that *breaks*, see [reduced-order homogenization with a matrix phase field](#s-roh-pfm) in `rom_engine`.

<a id="s-17f"></a>
## ⏳ Viscoelasticity: creep and relaxation

For epoxy above about 1% strain use the [glassy polymer model](#s-17h) instead.

Polymers such as epoxy keep deforming under constant load (creep) and lose stress at constant strain (relaxation). `fea_engine.viscoelasticity` models this with a generalised Maxwell material:
the stiffness falls from its sudden-load value to a long-term value, with one or more time constants. Elastic and viscoelastic materials can be mixed.

```python
# Units: GPa, mm, kN and hours
import numpy as np
from fea_engine import MaxwellMaterial, ViscoelasticCell, ViscoelasticStructure, fibre_cell_mesh, orthotropic_solid
from fea_engine.mesh import rectangle_mesh

# shear modulus loses 25% with a time constant of 1 hour and 25% with 100 hours; units GPa, mm, kN, hours
epoxy = MaxwellMaterial.isotropic(E=3.35, nu=0.35, prony=[(0.25, 0, 1.0), (0.25, 0, 100.0)])

# a bar held at x = 0, 10 MPa on the other end
mesh = rectangle_mesh(4, 1, 4, 1)
x = mesh.nodes
left, bottom, end = (np.flatnonzero(c) for c in (x[:, 0] < 1e-9, x[:, 1] < 1e-9, x[:, 0] > 4 - 1e-9))
bar = ViscoelasticStructure(mesh, epoxy, fixed=np.r_[2 * left, 2 * bottom + 1], kind="plane stress")
force = np.zeros(x.size)
force[2 * end] = 0.01 / 2
t = np.r_[0, np.geomspace(0.01, 1000, 60)]                    # starts with 0: sudden load
u = bar.run(t, force=force)
print(u[[0, -1], 2 * end[0]].round(5))                        # end displacement at once and after 1000 h: 0.01194, 0.02268 mm

# creep of a ply with elastic carbon fibres
carbon = orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, .239, .239, .311, axis="z")
mesh, phase = fibre_cell_mesh(0.59, "hexagonal", h=0.2)
ply = ViscoelasticCell(mesh, [epoxy, carbon], phase)
S = ply.creep(t)                                              # compliance (len(t), 6, 6); ply.relaxation(t): stiffness
print((S[-1].diagonal() / S[0].diagonal()).round(2))          # growth of the strain for xx, yy, zz, xy, yz, zx: 1.39 1.39 1.00 1.53 1.79 1.79
```

- **Material data.** `MaxwellMaterial.isotropic(E, nu, prony)` takes `(g, k, tau)`: the fractions of the shear and bulk modulus lost with time constant `tau`. `fit_prony(t, modulus)` gets them from a measured relaxation curve. `MaxwellMaterial(C_inf, [(C_i, tau_i), ...])` accepts any 6x6 stiffness.
- **Time steps.** A step of 0 applies a load suddenly. Steps can grow with time, for example `np.geomspace`. The method is stable for any step; the error falls four times when the step is halved.
- **Loads.** `run(times, force=, displacement=)` accepts constants or functions of time. In a unit cell, `step(dt, strain=, stress=)` prescribes either quantity per component (`nan` in `strain` = stress-controlled).
- **Temperature.** `material.shifted(a_T)` multiplies all times by a shift factor.
- **Vibration.** `material.carson(1j * omega)` is the complex stiffness (storage and loss).

![Creep of an epoxy bar and of a carbon/epoxy ply](fea_engine/examples/gallery/fea_14_viscoelastic_ply.png)

| Check | Result |
|---|---|
| Creep and recovery of a bar, plane stress and 3-D, against the closed form | within 0.005% |
| Relaxation at constant strain | exact for any step |
| Work = stored + dissipated energy | yes, to the accuracy of the time step |
| Layered material and fibre ply against the correspondence principle (elastic solves, no time stepping) | within 0.005% |

The epoxy data in the example are made up for illustration. [`epoxy_validation`](fea_engine/examples/epoxy_validation/README.md) compares the model with tests on a real epoxy: 2 to 8% error, adequate up to about 1% strain, too stiff above. **For LY556 epoxy the time-dependent predictions failed**: creep at 43 MPa and 50 °C is 12 to 45% too small and the damping of the ply in cyclic shear 5 to 14 times too small ([LY556 epoxy and ply](fea_engine/examples/epoxy_validation/README.md#ly556-epoxy-and-ply)).

Limits: small strain, linear (creep strain proportional to stress, so no yielding or damage), no inertia, no ageing. It is a separate solver and does not work through `FESystem` or the phase-field models.

<a id="s-17g"></a>
## 🔩 Viscoplasticity: permanent deformation that depends on speed

Meant for metals. For epoxy use the [glassy polymer model](#s-17h).

`fea_engine.viscoplasticity` adds a yield stress to the picture. Below it the material is elastic; above it, it flows permanently, and faster the further the stress exceeds it
(Lemaitre-Chaboche model). It works for structures and for unit cells of composites.

```python
# Units: GPa and seconds
import numpy as np
from fea_engine import ViscoplasticCell, ViscoplasticMaterial, fibre_cell_mesh, orthotropic_solid
from fea_engine.mesh import rectangle_mesh

# made-up epoxy, GPa and seconds: yields at 30 MPa, hardens by 30 MPa, overstress 80 MPa at a plastic strain rate of 1 per s
epoxy = ViscoplasticMaterial(E=3.35, nu=0.35, sigma_y=0.03, Q=0.03, b=80, K=0.08, n=8)

# one material point, pulled to 5% strain at two speeds; nan = stress-free direction
for rate in (1e-5, 1e-1):
    point = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), epoxy)
    strain, stress = point.run(np.linspace(0, 0.05 / rate, 41), strain=lambda t: [rate * t] + 5 * [np.nan])
    print(stress[-1, 0].round(4))                             # 0.0754, then 0.1108 GPa

# a ply across its fibres
carbon = orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, .239, .239, .311, axis="z")
mesh, phase = fibre_cell_mesh(0.59, "hexagonal", h=0.25)
ply = ViscoplasticCell(mesh, [epoxy, carbon], phase)
strain, stress = ply.run(np.linspace(0, 20, 21), strain=lambda t: [1e-3 * t] + 5 * [np.nan])
print(stress[-1, 0].round(4), ply.p.max().round(3))           # stress at 2% strain, largest plastic strain in the epoxy: 0.1232, 0.05
```

| Setting | Behaviour |
|---|---|
| `sigma_y`, `H`, `Q`, `b` | yield stress `sigma_y + H p + Q (1 - exp(-b p))`, `p` = accumulated plastic strain |
| `curve=[(p, yield stress), ...]` or a function | any other hardening, instead of `sigma_y`, `H`, `Q`, `b`: a table (constant after its last pair) or a function `p -> (yield stress, slope)` |
| `K`, `n` | overstress `K rate^(1/n)`; `K=0` gives ordinary plasticity, independent of speed |
| `kinematic=((C, gamma), ...)` | back-stresses for cyclic loading |
| `ViscoplasticMaterial.norton(E, nu, A, n)` | creep without yield stress, rate `A sigma^n` |

- **Tangent of a cell:** `ViscoplasticCell.tangent()` gives the macroscopic 6x6 tangent of the last step, for a finite element model that uses the cell as its material.
- **Structures:** `ViscoplasticStructure(mesh, materials, fixed, kind=...)` with `step(dt, force, displacement)` and `run(times, ...)`, as for viscoelasticity.
- **Elements:** in plane strain and 3-D use Quad8 or Hex20 with `quad_order=2`. Plastic flow keeps the volume, and linear elements become too stiff.
- **Time steps:** the error halves when the step is halved, so check your result with a smaller step. Steps that do not converge are halved automatically.
- **Large local strains:** a cell refuses strains above `max_strain = 0.5`. Between close fibres they can pass that at an average strain of a few percent; raise `cell.max_strain` if a small-strain answer is still what you want.
- **A published check:** [`liu2016_fibre_cell.py`](fea_engine/examples/unit_cell/liu2016_fibre_cell.py) repeats the 30 % fibre cell of Liu, Bessa & Liu (2016), 60 fibres in a plastic matrix. Stiffness 156.5 MPa (article 156.4), Poisson ratio 0.392 (0.39); with 16,840 Tri6 elements the stress curves are within 1.2 % of the article's for linear hardening and within 5 % (2 % above a strain of 0.01) for power-law hardening. Coarser meshes are too stiff in plasticity: 10 % at 5 % strain with 5,518 elements.

![60 fibre cell of Liu et al. (2016) and its stress-strain curves against the article](fea_engine/examples/unit_cell/liu2016_fibre_cell.png)
- **Collapse:** if the load is above the plastic limit there is no solution and `RuntimeError` is raised. Strains above 0.5 are refused too (`max_strain`), because the theory is for small strains.

![Cyclic loading, creeping cylinder and ply at three speeds](fea_engine/examples/gallery/fea_15_viscoplasticity.png)

| Check | Result |
|---|---|
| Without viscosity, against the package's J2 plasticity (3-D, back-stress, plane stress) | equal to solver tolerance |
| Flow stress at three strain rates, exact formula | equal to 1e-6 |
| Thick cylinder, steady creep stresses, exact solution | within 0.05% of the pressure (0.002% in the example) |
| Thick cylinder, plastic limit pressure `2 sigma_y / sqrt(3) ln(b/a)` | solved at 99.5% of it, refused at 100% |
| Stable amplitude in cyclic loading, known formula | within 0.3% |

All data in the example are made up for illustration. **Against tests on a real epoxy** ([`epoxy_validation`](fea_engine/examples/epoxy_validation/README.md)): fitted to three tests, the model predicted seven others (two slower pulls, three relaxation tests, 24-hour creep, stepped creep) with 1 to 5% rms error. The measured curves were rebuilt from published fits, not taken from raw data, and unloading was not tested. **For LY556 epoxy the time-dependent predictions failed**: creep at 43 MPa and 50 °C is 12 to 45% too small and the damping of the ply in cyclic shear 5 to 14 times too small ([LY556 epoxy and ply](fea_engine/examples/epoxy_validation/README.md#ly556-epoxy-and-ply)).

Limits: small strain, isotropic elastic part, yield independent of pressure (tests on two epoxies show a tension-to-shear strength ratio of 1.42 instead of the 1.73 of this model, see [`epoxy_validation`](fea_engine/examples/epoxy_validation/README.md#e-862-and-pr-520-epoxies-nasa)), no damage or failure: the ply curve keeps rising where a real ply would crack. It
is a separate solver and does not work through `FESystem` or the phase-field models.

### A fast reduced cell

`rom_engine.ReducedCell` replaces the full cell by a few displacement modes and a few integration points (POD and empirical cubature, after Lange et al. 2024). It has the same `step`, `run` and `tangent`.

```python
from rom_engine import ReducedCell, cell_snapshots

# make() returns a new, unloaded ViscoplasticCell; paths: list of (times, strain) used for training
data = [cell_snapshots(make(), times, strain=load) for times, load in paths]
W = np.hstack([w for w, s in data])
S = np.concatenate([s for w, s in data])
rom = ReducedCell(make(), W, S, n_modes=30, n_points=200)
strain, stress = rom.run(times, strain=lambda t: [0.05 * t, np.nan, 0, np.nan, 0, 0])
```

Measured on the 60-fibre cell of Liu et al. (9,000 elements), trained on nine straight strain paths and tested on four others ([`reduced_cell_liu2016.py`](rom_engine/examples/unit_cell/reduced_cell_liu2016.py)); error = largest in-plane stress error over the largest stress of the path:

| Modes, points | Uniaxial tension | Pure shear | Load and unload | Change of direction | Times faster than the full run |
|---|---|---|---|---|---|
| 10, 50 | 1.2 % | 3.0 % | 4.7 % | 6.8 % | 200 to 250 |
| 20, 100 | 0.9 % | 0.5 % | 2.3 % | 2.7 % | 130 to 150 |
| 30, 200 | 0.4 % | 0.4 % | 1.1 % | 1.9 % | 130 to 170 |
| 50, 400 | 0.3 % | 0.4 % | 1.0 % | 1.0 % | 100 to 125 |

![Reduced cell against the full cell on four load paths](rom_engine/examples/unit_cell/reduced_cell_liu2016.png)

Limits: the training runs cost about 13 minutes of full solutions for this cell, so the model pays off only when it is used many times. Errors are known only for the paths tested; amplitudes beyond the training range were not tried. The tangent was within 2 to 6 % of the full one after uniaxial tension. No thermal strains, no plane stress, no damage.

### A reduced cell without training runs: clustering

`rom_engine.ClusteringCell` is self-consistent clustering analysis (SCA, Liu et al. 2016). It needs an image of the cell and only elastic solutions to set up, so no plastic training runs.

```python
from fea_engine.material import D_solid3d
from rom_engine import ClusteringCell

# phase: (n, n) array of 0 (matrix) and 1 (fibre), n odd; 16 clusters in the matrix, 8 in the fibres
cell = ClusteringCell(phase, [matrix, D_solid3d(fibre)], [16, 8])
strain, stress = cell.run(times, strain=lambda t: [0.05 * t, np.nan, 0, np.nan, 0, 0])
```

Largest in-plane stress error on the 60-fibre cell of Liu et al., against the full cell with the fine mesh ([`clustering_cell_liu2016.py`](rom_engine/examples/unit_cell/clustering_cell_liu2016.py)):

| `reference`, clusters (matrix + fibres) | Uniaxial tension | Pure shear | Load and unload | Change of direction |
|---|---|---|---|---|
| `"regression"`, 16 + 8 | 7.0 % | 5.7 % | 6.7 % | 10.6 % |
| `"regression"`, 128 + 64 | 2.9 % | 2.1 % | 2.9 % | 5.9 % |
| `"shear"`, 16 + 8 | 3.7 % | 5.7 % | 3.7 % | 8.0 % |
| `"shear"`, 128 + 64 | 1.3 % | 2.1 % | 3.0 % | 4.6 % |

Set-up took 3 s for 16 + 8 and about a minute for 128 + 64; one load path then took 1 to 2 s and 8 to 50 s. The full cell needs 4 to 8 minutes per path.

![Clustered cell against the full cell on four load paths](rom_engine/examples/unit_cell/clustering_cell_liu2016.png)

The answer depends on the reference material. `"regression"` (default) is the fit of the article; `"shear"` keeps the Poisson ratio and fits the shear modulus only. It did better here, but it was chosen on these paths and is not from the literature. `"tangent"` and `"fixed"` were far too stiff. Limits: plane strain, small strain, no softening or damage.

### Which reduced cell?

Both against the same full cell (60 fibres, 16,840 elements, about 5 minutes per load path), on four paths inside the training range and one 60 % beyond it ([`compare_liu2016.py`](rom_engine/examples/unit_cell/compare_liu2016.py)):

| Model | Set-up | One path | Worst error in range | Beyond the range |
|---|---|---|---|---|
| POD, 20 modes, 100 points | 32 min | 0.4 s | 1.7 % | 0.9 % |
| POD, 30 modes, 200 points | 33 min | 0.5 s | 1.8 % | 0.5 % |
| POD, 50 modes, 400 points | 33 min | 0.7 s | 0.6 % | 0.2 % |
| SCA, Liu's fit, 16 + 8 | 3 s | 1.1 s | 10.6 % | 6.6 % |
| SCA, Liu's fit, 128 + 64 | 51 s | 11 s | 5.9 % | 2.6 % |
| SCA, shear fit, 16 + 8 | 3 s | 1.0 s | 8.0 % | 3.3 % |
| SCA, shear fit, 64 + 32 | 14 s | 3 s | 5.6 % | 1.7 % |
| SCA, shear fit, 128 + 64 | 51 s | 18 s | 4.6 % | 1.2 % |

![POD and clustering: accuracy, total cost and a path beyond the training range](rom_engine/examples/unit_cell/compare_liu2016.png)

- **Use POD** when accuracy matters and the model is run very often, for example at every integration point of a structure. It is cheaper than the full cell after about 6 load paths.
- **Use SCA** to explore: other materials or hardening laws on the same geometry need no new training, and its total cost stays below POD's for several hundred paths.
- The path beyond the range is simple tension, 1.6 times the training amplitude. It says little about other kinds of extrapolation.
- All numbers are for one 2-D cell, one hardening law and this Python code.

### Two scales: a reduced cell at every point of a structure

`rom_engine.ReducedCellMaterial` makes a `ReducedCell` the material of a `ViscoplasticStructure` ("FE2"). Every integration point carries its own cell state, and all points are solved together.

```python
from rom_engine import ReducedCellMaterial

structure = ViscoplasticStructure((nodes, elements), [ReducedCellMaterial(rom)], fixed, kind="plane strain", quad_order=2)
structure.step(1.0, displacement=values)          # structure.sig, structure.p (mean plastic strain of the cell's matrix)
```

A plate with a hole, stretched and unloaded, with a one-fibre cell at every point ([`two_scale_plate.py`](rom_engine/examples/unit_cell/two_scale_plate.py)):

| | 64 points, full cells | 64 points, reduced | 640 points, reduced |
|---|---|---|---|
| Time | 162 s | 5 s (31 times faster) | 40 s |
| Force against full cells | | within 0.08 % | |
| Stress and plastic strain at the points | | within 0.4 % | |

Training the reduced cell took 8 s, so it pays off already in this one analysis.

![Two-scale plate: force, plastic strain at the points, and the field on a fine plate](rom_engine/examples/unit_cell/two_scale_plate.png)

The cells were trained to strains of 0.05. The 64-point plate stays inside that; the fine plate reaches 0.059 at the hole, where the error was not measured. Check `structure.eps` against your training range. The cell takes all six strain components as given, so it suits plane strain and 3-D, not plane stress. The comparison uses a small cell: a full two-scale run with the 60-fibre cell is not practical here.

<a id="s-17h"></a>
## 🧪 Epoxy: relaxation that speeds up with stress

**Use this model for epoxy.** `GlassyPolymerMaterial` relaxes slowly at low stress and faster at high stress. Yielding, its dependence on speed, creep and damping all follow from one set of time constants. Tension speeds
relaxation up, compression slows it down. It works with `ViscoplasticStructure` and `ViscoplasticCell`, so also inside a ply.

```python
# Units: MPa and seconds
import numpy as np
from fea_engine import GlassyPolymerMaterial, ViscoplasticCell
from fea_engine.mesh import rectangle_mesh

# E-862 epoxy, MPa and s; the four numbers come from examples/epoxy_validation
epoxy = GlassyPolymerMaterial.from_decades(E=3454, nu=0.38, slope=0.1096, g_inf=0.0, sigma_0=2.209, alpha=0.13, decades=range(-6, 17))

for component, name in ((0, "tension"), (3, "shear")):
    for rate in (1e-4, 1.0):
        point = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), epoxy)
        strain = lambda t: [rate * t if i == component else np.nan for i in range(6)]          # nan = stress-free
        _, stress = point.run(np.linspace(0, 0.06 / rate, 31), strain=strain)
        print(name, rate, stress[-1, component].round(1))
# tension 0.0001 66.7
# tension 1.0 83.1
# shear 0.0001 37.8
# shear 1.0 46.0
```

- **Four numbers to fit:** `E`, `slope` and `g_inf` (how relaxation is spread over the decades of time), and `sigma_0` (stress sensitivity). Keep `alpha = 0.13` unless you have shear or compression tests.
- **What to fit to:** at least one pull to high stress, plus creep, relaxation or vibration tests. Pulls alone do not determine creep.
- **Temperature:** `a_T` multiplies all times.
- **`p`** at the Gauss points holds the logarithm of the speed-up: 0 at rest, 2.3 = ten times faster.

![Epoxy model against tests on four resins](fea_engine/examples/epoxy_validation/glassy_polymer_validation.png)

| Resin | Fitted to | Predicted |
|---|---|---|
| SR 1500 | creep for 300 s, fastest pull | seven other tests within 1 to 4% |
| E-862, PR-520 (NASA) | slow pull, stiffness against frequency | relaxation in 1 hour 10.7 / 11.6% (tests 10.0 / 13.1%); shear at 2.5 per s within 1% at large strain, at 700 per s 10 to 14% low |
| LY556 | two pulls, creep at 50 °C | slowest pull 6%; **loop of a T700 ply in cyclic shear 2 to 3.5 times too small** |

**Fitting to your own tests.** `polymer_laws_torch.fit` finds any of the parameters from pulls, shear and creep tests. The default, finite differences, needs no PyTorch and is the faster choice for a few parameters: 18 s against 36 s for four parameters and three LY556 tests, with the same result. `gradients="torch"` gives exact derivatives, also through cracking.

```python
import numpy as np
from fea_engine import polymer_laws_torch as pl

# LY556 epoxy pulled at 1200 % per hour: strain, stress in MPa
e = np.array([0.5, 0.75, 1.0, 1.6, 1.8, 2.1, 2.4, 2.8, 3.1, 3.4, 3.6, 3.8, 3.95]) / 100
s = [14.3, 21.8, 29.1, 46.0, 51.0, 58.2, 64.6, 72.3, 77.5, 81.8, 84.0, 86.3, 87.6]
pull = dict(times=e / 0.00333, strain=e, data=s)
params, result = pl.fit([pull], start=dict(E=3300.0, sigma_0=6.0), fixed=dict(slope=-0.0177, g_inf=0.0),
                        bounds=dict(E=(2e3, 6e3), sigma_0=(1, 40)))                     # gradients="torch": exact gradients
print(params)
```

- **`point_test`** simulates one test and returns a torch tensor that can be differentiated with respect to the parameters, for your own optimisation.
- **Several tests at once:** each entry of the list may have its own `component` (0 = pull, 4 = shear), `a_T` (temperature shift), `weight` and either `strain` or `stress`. `nan` in `data` marks times without a measurement.
- **Cracking:** add `strength` and `toughness` to the parameters and `size` (element size) to the test.
- **It is for fitting, not for speed.** Cells and structures always use the NumPy materials. Complete example: `examples/epoxy_validation/fit_with_gradients.py`.

Limits: small strain, isotropic, no softening after yield, no damage or failure, not tested in compression or unloading. The steps are first-order accurate, so check with smaller ones. Details: [stress-activated relaxation](fea_engine/examples/epoxy_validation/README.md#one-model-for-all-stress-activated-relaxation).

<a id="s-17i"></a>
## 🔗 Fibres that come loose: strength of a ply

`BondedCell` is a unit cell whose fibres are attached by a bond that can open, slide and rub.

```python
# Units: um, MPa and seconds
import numpy as np
from fea_engine import Bond, BondedCell, GlassyPolymerMaterial, fibre_cell_mesh, orthotropic_solid

epoxy = GlassyPolymerMaterial.from_decades(E=3741, nu=0.35, slope=-0.0177, g_inf=0.0, sigma_0=7.50)        # LY556, MPa and s
fibre = 1e3 * orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, .239, .239, .311, axis="z")
mesh, phase = fibre_cell_mesh(0.61, "hexagonal", h=1.05, radius=3.5)                                     # lengths in um
bond = Bond(N=33, S=99, G=2.0, K=1e5, friction=0.0, viscosity=0.5)        # strength in opening and sliding (MPa), toughness (J/m2)
ply = BondedCell(mesh, [epoxy, fibre], phase, bond)
for e in np.linspace(0, 0.008, 25)[1:]:                                   # pull along y at 1e-4 per s
    ply.step(e / 1e-4 - ply.time, strain=[np.nan, e] + 4 * [np.nan], tol=1e-7)
print(ply.stress[1].round(1), ply.damage.max().round(2))                  # 36.9 0.99  (stress in MPa, broken share of the worst point)
```

- **Units:** with lengths in um and stresses in MPa, toughness is in J/m2.
- **`K`** is a stiffness against interpenetration and elastic opening. Keep it far above `E / element size`; `G` must be larger than `N**2 / (2 K)`.
- **`viscosity`** (s) helps the solver when the bond snaps. Check that a smaller value gives the same strength.

![Strength and shear loop of a T700/LY556 ply](fea_engine/examples/epoxy_validation/ply_strength.png)

**What it shows for a T700/LY556 ply** (epoxy fitted to epoxy tests only):

| | Perfect bond, nothing fitted | Bond weak in opening only (33 MPa, fitted) | Bond equally weak in sliding | Measured |
|---|---|---|---|---|
| Strength across the fibres (MPa) | 61 to 77 | **37 to 43** (fitted) | 33 to 34 | 36 +- 5 |
| Strength in shear (MPa) | 48 (see below) | 49 (see below) | 29 | 52 +- 5 |

The bond sets the strength across the fibres. **The shear values of this table hold for regular packing only;** with random fibres use an epoxy that cracks, see below. The bond does **not** explain the wide loop in cyclic shear: it is undamaged at that load. Details: [strength of the ply](fea_engine/examples/epoxy_validation/README.md#strength-of-the-ply-epoxy-or-bond).

**Random fibres and cooling.** Replace the mesh by a periodic cell with randomly placed fibres, and add thermal strains (one per phase; they are kept in later steps):

```python
mesh, phase = fibre_cell_mesh(0.61, "random", h=1.05, radius=3.5, n_fibres=6, seed=1, min_gap=0.42)
ply = BondedCell(mesh, [epoxy, fibre], phase, bond)
for a in np.linspace(0, 1, 13)[1:]:                                       # cooling by 100 K in one hour
    ply.step(300.0, stress=np.zeros(6), thermal=[-100 * a * 60e-6, -100 * a * np.array([10e-6, 10e-6, -0.5e-6, 0, 0, 0])], tol=1e-7)
```

The triangles are smoothed: at this element size the smallest angle is about 19 degrees or more. `mesh.check_angles()` shows it.

Across the fibres this gives 36 to 39 MPa without and 40 to 42 MPa with cooling (three arrangements).

**Epoxy that softens and cracks.** `CrackingMaterial` adds a strength and a toughness to any material of this chapter. The strength of the ply is then the largest load; no extra failure rule is needed:

```python
from fea_engine import CrackingMaterial

tough = CrackingMaterial(epoxy, strength=74.5, toughness=92.0)            # MPa in tension, J/m2; both from tests of the pure resin
mesh, phase = fibre_cell_mesh(0.61, "hexagonal", h=1.05, radius=3.5)
ply = BondedCell(mesh, [tough, fibre], phase, bond)
for g in np.linspace(0, 0.026, 27)[1:]:                                   # shear along the fibres at 2e-4 per s
    ply.step(g / 2e-4 - ply.time, strain=4 * [np.nan] + [g, np.nan], tol=1e-7)
print(ply.stress[4].round(1))                                             # 51.3  (MPa)
```

![Epoxy that softens and cracks](fea_engine/examples/epoxy_validation/ply_cracking.png)

- **Shear strength of the T700/LY556 ply: 50 to 55 MPa** for three random arrangements with and without cooling, measured 52 +- 5. Nothing was fitted to it. It follows the strength of the epoxy, about 0.71 times its tensile strength. Toughness hardly matters, because the gaps between fibres are far smaller than the length
  over which epoxy cracks.
- **Element size** is taken into account: the energy per crack area does not depend on the mesh. Elements must be smaller than `2 E toughness / strength**2`.
- **`max_strain`:** cells refuse local strains above 0.5. Set `ply.max_strain = 2.0` to follow the load past its maximum, but do not trust details there.
- **`p`** at the Gauss points holds the strain used for tearing.

**Pressed across the fibres, the same model is too low:** 126 to 164 MPa in random cells of 6 fibres and 132 to 141 MPa with 12, against 164 +- 8 measured. Here the bond decides: its sliding strength and the friction on broken faces (`Bond(..., friction=...)`), both unknown for this ply. Use at least 12 fibres for compression;
in shear and tension 6 are enough. Details: [pressed across the fibres](fea_engine/examples/epoxy_validation/README.md#pressed-across-the-fibres).

**With bond data from published tests on single fibres** (`Bond(33, 92, 2, 1e5, friction=0.35)`, other carbon/epoxy composites) the same ply reaches 153 MPa in compression, 51 in shear and 40 across the fibres: within 12% of all three tests. A second published strength, 63 MPa, gives only 132 MPa in compression, so measure the bond of your own material if compression matters. Details: [bond strength and friction](fea_engine/examples/epoxy_validation/README.md#bond-strength-and-friction-from-tests-on-single-fibres).

Limits: 2-D cross-section, small strain, one damage variable for all directions. Details: [epoxy that softens and cracks](fea_engine/examples/epoxy_validation/README.md#epoxy-that-softens-and-cracks).

<a id="s-17j"></a>
## 🧱 Delamination in 3-D: curved crack fronts

`DelaminationFE3D` joins two solid parts of bricks or tetrahedra with an interface that can open and slide. The front of the delamination takes its own shape.

```python
# Units: N, mm and MPa
import numpy as np
from fea_engine import CohesiveLaw3D, DelaminationFE3D, split_interface
from fea_engine.mesh import box_mesh

m = box_mesh(40.0, 5.0, 3.0, 80, 5, 4)                                       # beam 40 x 10 x 3 mm, half of the width
above = m.nodes[m.elements].mean(axis=1)[:, 2] > 1.5
nodes, elements, minus, plus = split_interface(m.nodes, m.elements, above)     # cut open at half height
law = CohesiveLaw3D(K=1e5, t_n=30, t_s=30, G_Ic=0.28, G_IIc=0.8, eta=2.0, viscosity=0.001)
beam = DelaminationFE3D(nodes, elements, minus, plus, law, E=70e3, nu=0.3,
                        cracked=nodes[minus].mean(axis=1)[:, 0] < 20)              # cracked up to x = 20

end = np.flatnonzero(nodes[:, 0] > 39.99)
middle = np.setdiff1d(np.flatnonzero(nodes[:, 1] < 0.01), end)                    # plane of symmetry
low, high = (np.unique(face[nodes[face][:, :, 0] < 0.01]) for face in (minus, plus))
held = np.r_[3 * end, 3 * end + 1, 3 * end + 2, 3 * middle + 1, 3 * low + 2, 3 * high + 2]       # unknown = 3 * node + direction
for v in np.linspace(0.1, 2.0, 20):                                           # opening
    beam.step(held, np.r_[np.zeros(3 * len(end) + len(middle)), np.full(len(low), -v / 2), np.full(len(high), v / 2)])
print(round(2 * beam.reaction[3 * high + 2].sum(), 1), round(beam.cracked_area(), 1), beam.jumped)
# 26.8 129.8 0      load for the full width (N), cracked area of the half (mm2), sudden jumps
```

- **Laminates:** give `C` with one 6x6 stiffness per ply direction and `phase`, the number of the stiffness of every element, instead of `E, nu`.
- **Element length:** at least three elements in the softening zone ahead of the crack, whose length is about `E * G / t_n**2` or less in thin arms. Too coarse is unsafe: 1 mm elements with a 60 MPa interface made a similar beam 40% too strong. A lower strength `t_n` allows longer elements and hardly changes the crack growth.
- **`viscosity`** helps convergence, but must stay far below `t_n**2 / (2 K G_Ic)`. In the validation 0.02 made the beam 10% too strong, 0.001 changed nothing.
- **Sudden jumps:** if a whole front breaks at once, no small step can follow it. The jump is passed with temporary viscosity and counted in `jumped`; `jumps=False` in `step` raises an error instead.
- **Partly cut planes:** `split_interface(..., region=...)` cuts only the faces you choose.
- **Results:** `U`, `reaction`, `damage`, `traction`, `separation` (opening and two slidings), `dissipated()`, `broken` (points that carry no load any more), `cracked_area()` (their area). Do not read the crack length from `damage > 0.99`: in a stiff interface such a point can still carry most of its strength.
- **`residual`**: stiffness kept by a broken interface, default `1e-12`. Up to version 1.1.0 it was `1e-8`, which pulled noticeably on open cracks in very stiff interfaces.

![Curved crack fronts](fea_engine/examples/delamination_3d/curved_fronts.png)

| Validation | Result |
|---|---|
| Double cantilever beam, 20 mm wide | load within 2% of beam theory (0.98 for a wide, 1.01 for a narrow beam); the front runs 1.1 to 1.5 mm ahead in the middle; straight without Poisson effect |
| Circular delamination in a plate, central load | grows at constant load, 1.5 to 2% below thin-plate theory |

The loads change by at most 0.4% with finer elements. Script: `examples/delamination_3d/curved_fronts.py`.

Limits: small strain and small rotations, linear elastic plies, no friction on the cracked faces, the crack stays in the given plane.

<a id="s-17k"></a>
## 🧊 Phase-field cracks in 3-D

`PhaseFieldFE3D` is the 3-D version of `PhaseFieldFE` for 8-node bricks and 4-node tetrahedra: cracks start, grow and turn without a given path.

```python
# Units: kN and mm
import numpy as np
from fea_engine import PhaseFieldFE3D
from fea_engine.mesh import box_mesh

m = box_mesh(1.0, 0.5, 0.25, 20, 10, 5)                                    # mm; upper half of a plate with an edge crack
x = m.nodes
plate = PhaseFieldFE3D(x, m.elements, E=210.0, nu=0.3, Gc=2.7e-3, ell=0.1, split="he", irreversibility="bound")       # kN, mm
area = plate.initialize_crack((x[:, 1] < 1e-9) & (x[:, 0] < 0.501))            # nodes of the crack from the start

ahead = np.flatnonzero((x[:, 1] < 1e-9) & (x[:, 0] > 0.501))                  # plane of symmetry, not cracked yet
top = np.flatnonzero(x[:, 1] > 0.499)
held = np.unique(np.r_[3 * ahead + 1, 3 * top, 3 * top + 1, 3 * top + 2])       # unknown = 3 * node + direction
for v in np.linspace(5e-4, 4e-3, 8):
    info = plate.step(held, np.where(np.isin(held, 3 * top + 1), v, 0.0))
    print(round(v, 4), info["iterations"], round(info["reaction"][3 * top + 1].sum(), 3), round(plate.crack_surface(), 3))
# opening, iterations, force (kN), crack area (mm2)
# 0.0025 10 0.092 0.08
# 0.003 24 0.089 0.09
# 0.004 7 0.01 0.145          broken
```

- **Energy split:** `split="he"` is the general choice, also for plies; `"amor"` is for isotropic material; `"none"` is about 3 times faster, but material then cracks under compression too. Always use a split if parts are pressed or sheared.
- **Plies:** `C` (6x6) instead of `E, nu`, and `A=fibre_tensor([1, 0, 0], ratio)` if a crack across the fibres costs `ratio` times as much. Several plies: one `C` and `A` each and `phase`, the number for every element.
- **Models:** `"AT2"` (default) softens from the first load on, `"AT1"` is elastic up to a threshold.
- **Elements:** at least two per `ell` where the crack runs; keep neighbouring elements of similar size.
- **Whole analyses:** `phase_field_run_displacement_control(model, fixed_dofs, load_dofs, pattern, amplitudes)` works as in 2-D.
- **Symmetric models:** a running crack may turn up or down equally well, and rounding decides. Model half of the part if you need a unique result.
- **Watching a running crack:** call `step(..., max_iter=6)` repeatedly and set `model.U, model.d = info["U"], info["d"]` until `info["converged"]`, as in the example `fea_18`. This also lets you save and resume long steps.

![A corner crack grows through a bar](fea_engine/examples/gallery/fea_18_crack_3d.png)

Cost on one core. A load step takes 4 to 13 iterations before the crack runs, 100 to 300 while it runs and sometimes several hundred when it breaks through:

| Bricks | Seconds per iteration, `split="none"` | Same, `split="he"` | Memory |
|---|---|---|---|
| 3,456 | 0.25 | 0.8 | 0.2 GB |
| 16,000 | 1.3 | 4.4 | 0.4 GB |
| 65,536 | 6 | 18 | 0.6 to 0.8 GB |


- **Toughness and mesh:** the broken row of elements costs energy itself, so the crack is tougher than the `Gc` you give. Divide `Gc` by the factor below, with `h` = element height at the crack. Example: `h = ell / 2` and AT1 make a full model 19% and a half model 38% too tough.

| | Crack inside the model | Half model, crack on its edge |
|---|---|---|
| AT1 | 1 + 3 h / (8 ell) | 1 + 3 h / (4 ell) |
| AT2 | 1 + h / (2 ell) | 1 + h / ell |

- **`ell` against the size of the part:** damage beside the crack weakens thin arms. Keep `ell` below about 1/30 of the arm thickness. In beams of uniform material the crack may also leave its plane and break an arm; tougher elements beside the plane act like side grooves.

![Straight cracks in 3-D](fea_engine/examples/phase_field_3d/straight_cracks.png)

| Validation script `examples/phase_field_3d/straight_cracks.py` | Result |
|---|---|
| Plate with edge crack in plane strain, pulled and sheared, until broken | load equal to the 2-D code to 1e-6; the sheared crack turns the same way |
| Double cantilever beam, `Gc` corrected beforehand | load 0.97 to 1.01 of beam theory, front ahead in the middle of the width |
| Penny-shaped crack (`curved_cracks.py`) | critical stress 0.89 / 0.92 / 0.94 of Sneddon's for `ell` = 0.15 / 0.10 / 0.07 of the crack radius |
| Crack under tension and out-of-plane shear (`curved_cracks.py`) | twists smoothly from the notch towards the expected plane: 26 degrees where 30 are expected, 17 where 20 are expected (`ell` = 0.07, shifted nodes) |

![Curved cracks in 3-D](fea_engine/examples/phase_field_3d/curved_cracks.png)

- **Cracks that turn: shift the nodes.** Flat planes of a regular brick mesh hold a crack that wants to turn by a small angle: with 2 elements per `ell` it turned by 1 degree, with shifted nodes by 7. One line removes the planes:

```python
nodes = shifted_nodes(mesh.nodes, mesh.elements, keep=notch_nodes)       # from fea_engine; the surface and notch_nodes stay
```

- **Angles also need a small `ell`:** compared with the size of the part, 1/8 gave 11 of the expected 20 degrees, 1/12 gave 15, 1/17 gave 17. Compare two values of `ell`.
- **Small cracks:** the critical stress is too low by roughly `0.9 ell / a` for a crack of radius `a`.

Limits: small strain, static, no cohesive model (PF-CZM), no friction in closed cracks.

<a id="s-17l"></a>
## 🧊 Ply cracks that start a delamination

`CrackedLaminateFE3D` joins the two models above: plies crack by phase field, the interface opens by cohesive elements. A ply crack that arrives at the interface runs through it or turns along it.

```python
# Units: kN and mm
import numpy as np
from fea_engine import CohesiveLaw3D, CrackedLaminateFE3D, split_interface
from fea_engine.mesh import box_mesh

m = box_mesh(1.52, 1.2, 0.04, 38, 30, 1)                                       # mm; half of a strip pulled along x, one element thick
above = m.nodes[m.elements].mean(axis=1)[:, 1] > 0.6
x, el, lower, upper = split_interface(m.nodes, m.elements, above)              # interface at y = 0.6
Gc, ell, h = 1e-3, 0.08, 0.04                                                  # kN, mm
weak = CohesiveLaw3D(3e3, 0.1, 0.1, 0.1 * Gc, 0.1 * Gc, eta=1.0, viscosity=1e-3)
strip = CrackedLaminateFE3D(x, el, lower, upper, weak, E=70.0, nu=0.3, Gc=Gc / (1 + 0.75 * h / ell), ell=ell, model="AT1")

left, end = x[:, 0] < 1e-9, np.flatnonzero(x[:, 0] > 1.519)
strip.initialize_crack(left & (x[:, 1] < 0.29))                                # notch, runs straight at the interface
held = np.unique(np.r_[3 * np.flatnonzero(left & (x[:, 1] > 0.29)), 3 * end, 3 * np.arange(len(x)) + 2, 3 * end[x[end, 1] < 1e-9] + 1])
for v in np.arange(3e-3, 6.1e-3, 5e-4):
    values = np.where(np.isin(held, 3 * end), v, 0.0)
    info = strip.step(held, values, max_iter=50)
    while not info["converged"]:                                               # a long step: go on with the same values
        info = strip.step(held, values, max_iter=50)
    crack = x[left & (strip.d > 0.95), 1].max()
    print(round(v, 4), round(crack, 2), round(strip.cracked_area() / 0.04, 2))
# end moved by, tip of the ply crack, length of the delamination (mm)
# 0.004 0.28 0.0
# 0.0045 0.48 0.0
# 0.006 0.56 0.34         stopped below the interface, delamination grows
```

- **Interface strength below ply strength:** in an AT1 model the ply softens in shear at `sqrt(3 G Gc / (8 ell))`. If the interface is stronger, the ply softens beside it and no delamination starts.
- **Toughness and mesh:** correct `Gc` for the element size as in the section on phase-field cracks.
- **Long steps:** `step` stops after `max_iter` rounds. While `converged` is `False`, call it again with the same values.
- **Energy:** `energies()` and the result of `step` give elastic energy, ply cracks and delamination; compare their sum with `work`. Subtract the energy of the notch first.
- **Cracks along the interface inside a ply** cost the full toughness; the missing half of their damage profile is added automatically.

![Ply crack and delamination](fea_engine/examples/phase_field_3d/ply_crack_delamination.png)

| Validation script `examples/phase_field_3d/ply_crack_delamination.py` | Result |
|---|---|
| Crack arrives at an interface of 100 MPa | turns along it up to a toughness ratio of 0.2, runs through from 0.25; He & Hutchinson: about 1/4 |
| Same, stronger interface | 200 MPa: turns only at 0.15; 300 MPa: always runs through |
| [0/90]s laminate, ply crack tunnels across the width | at 0.55 to 0.575% strain, thin-crack theory 0.627% |
| Same, interface | softens along the ply crack, but no point is broken up to 0.80% strain |
| Slice of the laminate with a complete ply crack | delamination breaks free at 0.70% strain and then grows at 1.04 times the load for a long one; same with 0.04 and 0.02 mm elements |
| Energy balance of the laminate | within 0.3% of the work. The only loss is at the sudden tunnelling step, 11% of the crack energy there |

Limits: the 3-D run ends at 0.80% strain; at 0.825% the interface gives way along the whole length and the step did not finish in reasonable time. Material data of the laminate are typical values, and it was not compared with a test. The run takes about an hour.

<a id="s-17b"></a>

## ⚡ Batched nonlinear element kernels and vectorised assembly

**Opt-in; off by default.** A nonlinear (total-Lagrangian) element has no precomputed matrix: its force and tangent depend on the current displacement and are recomputed in every Newton iteration. The default assembly does this one element at a time in Python, which for small elements costs mostly interpreter time. The batched path computes the force and tangent of all elements of a block at once with array operations, keeps the global tangent sparse, and lets the Newton drivers use a sparse LU factorisation. The loop versions stay the default and the reference; every batched result is tested against them.

### The idea

Per element and Gauss point the work is `F = I + (∂N/∂X)ᵀ u_e`, `E = ½(FᵀF − I)`, `S = D:E`, then the force `f_e = Σ_g w_g J0_g B(u_e)ᵀ S` and the tangent `K_e = Σ_g w_g J0_g [B(u_e)ᵀ D B(u_e) + geometric term]`. All elements of a block share the reference-configuration shape-function gradients per Gauss point, so the batched kernel stacks coordinates `(E, n_nodes, dim)` and displacements `(E, ndof)` and replaces the element loop by contractions over the element and Gauss-point axes. Three things carry the speed-up:

- no Python loop over elements (the main gain for 2-D elements, whose arithmetic per element is tiny);
- the Gauss-point sum is folded into one product of contraction length `G × 6`, about 1.9x to 2.0x faster than `G` small products for the 3-D hexahedron (plan measurement);
- the reference gradients and the CSR sparsity pattern, with the position of every element-matrix entry in the CSR data array, are computed once per block, so each assembly is one `bincount` and no `n × n` array is ever built.

### Using it

```python
fes.batch_support_report()          # per block: element, number of elements, and why a block cannot be batched (None = it can)
f = fes.assemble_internal_force(u, mat, vectorized=True)                       # batched force
K = fes.assemble_tangent_stiffness(u, mat, vectorized=True, sparse=True)      # scipy CSR tangent
print(fes.last_assembly_modes)      # {'q': 'batched'}   or   {'q': 'loop (reason)'}
```

`fes.batched = True` switches a whole analysis; an explicit `vectorized=` argument overrides it. The nonlinear drivers take the sparse path with `sparse_tangent=True` (a keyword of `solve_nonlinear_static`, `solve_nonlinear_displacement_control`, `solve_nonlinear_arc_length` and `solve_nonlinear_transient`, or a field of `NewtonOptions`):

```python
from fea_engine.nonlinear_solver import solve_nonlinear_static
from fea_engine.newton_options import NewtonOptions
fes.batched = True
load_factors, U_hist = solve_nonlinear_static(fes, mat, n_steps=10, sparse_tangent=True)
opts = NewtonOptions(sparse_tangent=True, lu_ordering="COLAMD", reuse_factorization=False)
```

On a small `Quad4PlaneStressTL` plate (24 × 8 elements) the batched force agreed with the loop to 6.5e-15 relative and the CSR tangent with the dense one to 1.5e-15.

| Element | Batched kernels |
|---|---|
| `Quad4PlaneStressTL`, `Tet10SolidTL` | yes (the loop code is untouched and is the reference) |
| `Hex8SolidTL`, `Hex20SolidTL` | yes; new 3-D total-Lagrangian solids, each written twice (a plain per-Gauss-point reference and the batched kernel) so the two check each other |
| `Quad4Marguerre` | yes; the shallow-shell kernels compute their own projected geometry (`batch_uses_geometry = False`), so `FESystem` passes only the DOF map |
| other elements | not batched; the block stays on the loop |

Blocks with path-dependent state (plasticity), contact elements added one by one with `add_contact_element`, and springs stay on the per-element loop, and the report says so per block. Large blocks are chunked automatically so that the working memory stays under a budget (256 MB default; set `chunk_size=` to override): a Hex20 3x3x3 strain-displacement array alone is 78 kB per element, so an unchunked 10⁵-element block would need gigabytes. Chunked and unchunked results agree to summation order, not bit for bit.

### Related pieces

- **Many contact pairs in one call.** `ContactSet2D` / `ContactSet3D` with `fes.add_contact_set(...)` (KD-tree candidate search, penalty law of the per-pair elements); see "Parameter sweeps and shared solver options", where the penalty-tangent caveat is described.
- **Element responses for hyper-reduction.** `fes.element_forces(u, mat, elements=None)`, `fes.element_tangents(...)` and `element_forces_local(elements, U_local, mat)`; on the `rom_engine` side `ecsw_training_matrix_batched`, `ECSW.fit_batched` and `nonlinearity_indicator_batched` run without a Python loop over elements and snapshots. `rom_engine` still does not import `fea_engine`: the hooks take plain callables.
- **Constraints.** `fes.eliminate_constraints()` for homogeneous linear constraints in nonlinear analysis.
- **Torch.** `fea_engine.batched_kernels_torch` has torch versions of the same kernels (`device="cpu"` or `"cuda"`).

### Measured

Measured on 12 CPUs. The reference route was timed once, the batched route is the minimum of five runs, and agreement is the maximum relative difference to the loop:

| Case | Elements / DOFs | Force | Tangent | Sparse LU against dense solve | Agreement |
|---|---|---|---|---|---|
| `Quad4PlaneStressTL` | 1,600 / 3,362 | 102x | 64x | 12.7x | 8.4e-15 |
| `Hex8SolidTL` | 1,536 / 6,075 | 47x | 35x | 3.3x | 4.1e-15 |
| `Hex20SolidTL` | 432 / 6,951 | 23x | 17x | dense not run | 7.1e-15 |
| `Tet10SolidTL` | 768 / 4,131 | 41x | 53x | 1.8x | 4.2e-15 |

Contact search 89x (2-D) and 151x (3-D), contact force 51x and 106x; hyper-reduction on 400 elements: training matrix 92x, reduced force 11x, indicator 76x, same 13 elements selected. In the torch test with 1,536 Hex8 elements, CPU torch was 3.3x (force) and 2.5x (tangent) faster than NumPy; CUDA 2.9x and 1.1x. On the one case timed, the GPU was no faster than torch on the CPU.

### Limits and when not to bother

- **The gain depends on the element.** A 3-D hexahedron is compute-bound: a batch-of-one call of the same kernel was only about 1.1x slower (tangent) than the batched one in the plan's measurement, so most of the 3-D gain comes from the folded kernel, the sparse tangent and the cheaper solve, not from removing the loop. At around 11,000 DOFs the sparse solve, not the assembly, dominates. For a small model the default is fine.
- **Single runs on one machine**: direction and order of magnitude, not precise ratios.
- `reuse_factorization=True` (modified Newton) needs fewer assemblies and more iterations and can diverge; `lu_ordering` is problem dependent and no ordering is faster by default. Both stay off unless you ask.
- Not tested: meshes of 10⁵ elements, batched friction, updating contact pairs during a solve.

Plan, research and every number above: `fea_engine/docs/batched_nonlinear_kernels_plan.md`; benchmark: `paper/experiments/e10_batched_kernels.py`. Tests: `fea_engine/tests/test_sparse_newton.py`, `test_quad4_tl_batched.py`, `test_hex_tl_batched.py`, `test_tet10_tl_batched.py`, `test_batched_kernels_foundation.py`. The note with the full table is in the repository `README.md`.

---

<a id="s-18"></a>

## 📦 Batched workflows: iterative solvers and adaptive mesh refinement

Two independent large-model capabilities, both opt-in (the direct solve
above remains the default and is unaffected by either).

**Iterative solvers** (`iterative_solvers.py`) — for a system too large
for a dense/sparse-direct factorization to be the best choice,
`preconditioned_cg` runs a Jacobi- or SSOR-preconditioned conjugate
gradient solve directly against `FESystem`'s own assembled `Kff`/`Ff`:

```python
from fea_engine.iterative_solvers import preconditioned_cg, ssor_preconditioner

Kff = sys.K.tocsr()[free, :][:, free]     # or sys.K[np.ix_(free, free)] if dense
Ff = sys.F[free]

x_plain, n_iter = preconditioned_cg(Kff, Ff, tol=1e-8)               # no preconditioner
M_ssor = ssor_preconditioner(Kff, omega=1.0)
x_ssor, n_iter_ssor = preconditioned_cg(Kff, Ff, M=M_ssor, tol=1e-8)  # SSOR-preconditioned
```

Run on the Quickstart cantilever (624 free DOF): unpreconditioned CG
took **116 iterations**; SSOR preconditioning cut that to **58** — both
converged to the same solution as `sys.solve_static()` to within
`2.2e-15` absolute. `jacobi_preconditioner`/`incomplete_cholesky0` are
also available (same `M=` contract); `multigrid_solve` (a V-cycle/
W-cycle geometric multigrid, `structured_quad_hierarchy` builds the mesh
hierarchy) is the next step up for genuinely large structured meshes
where even a preconditioned CG's iteration count grows with mesh size.

`preconditioned_cg` also takes `backend="scipy"` (default, unchanged) /
`backend="torch"` + `device=` — with
`jacobi_preconditioner_torch()`/`ssor_preconditioner_torch()` as the
torch-native preconditioners (IC(0) stays SciPy-only; passing it on the
torch path raises `TypeError` rather than silently misbehaving), and
this composes directly with `FESystem.solve_static(method="cg"/"pcg",
backend="torch")` — the same `backend=` this whole section starts from,
no longer restricted to the direct-solve path. With PyTorch installed, 9/9 `preconditioned_cg` tests and 17/17 `solve_static()` tests passed, agreeing with the SciPy path to about `1e-6` relative.

**Adaptive mesh refinement** (`adaptivity.py`) — the capstone loop:
solve, estimate the per-element error, mark elements, refine locally
(conforming Rivara longest-edge splits, `Tri3PlaneStress` only), and
re-solve, automatically, without you hand-picking a refined mesh:

```python
import numpy as np
from fea_engine.mesh import Mesh, rectangle_mesh, weld_meshes
from fea_engine import Tri3PlaneStress, D_plane_stress, Material
from fea_engine.adaptivity import adaptive_refine_solve

mat = Material(E=2.1e11, nu=0.3)

def _quad_to_tri3(qmesh):
    tris = [[e[0], e[1], e[2]] for e in qmesh.elements] + \
           [[e[0], e[2], e[3]] for e in qmesh.elements]
    return Mesh(qmesh.nodes.copy(), np.array(tris), dim=2)

# L-shaped domain, re-entrant corner at (1,1) -- the canonical case
# adaptive refinement exists for: the exact solution has a corner
# singularity a uniform mesh converges to only very slowly.
A = rectangle_mesh(2.0, 1.0, 8, 4)
B = rectangle_mesh(1.0, 1.0, 4, 4, x0=0.0, y0=1.0)
mesh0 = _quad_to_tri3(weld_meshes(A, B))

def setup(fs, mesh):
    for n in mesh.nodes_on_line(axis=0, value=0.0):
        fs.fix_dofs([n], [0, 1])
    edge = [n for n in mesh.nodes_on_line(axis=1, value=1.0) if 1.0 <= mesh.nodes[n, 0] <= 2.0]
    for n in edge:
        fs.F[fs.npn * int(n) + 1] += -5000.0 / len(edge)

history = adaptive_refine_solve(mesh0, Tri3PlaneStress(), D_plane_stress(mat), setup,
                                 estimator="zz", marking="fixed_fraction",
                                 marking_param=0.3, max_refinements=4, verbose=True)
```

Run as written, five ZZ-recovery-driven refinement steps took the mesh
from 96 to 486 elements while the estimated total error dropped
monotonically from `8.818e-03` to `3.970e-03` — concentrating new
elements exactly where the re-entrant corner needs them, not uniformly
everywhere. `estimator="jump"` (inter-element traction jump) is the
alternative estimator; `marking="threshold"`/`"equidistribution"` the
alternative marking strategies; pass `tol=` instead of relying on
`max_refinements` to stop once the estimated error meets a target.

**Mesh optimization** (`mesh_optimization.py`) — the same Rivara splits,
driven by a callback instead of a built-in estimator, so you can improve
a mesh from **element quality** (no solve) or from a **ZZ1 relative
energy error** after each plane-stress solve:

```python
from fea_engine import D_plane_stress, Material, optimize_mesh
from fea_engine.mesh import rectangle_mesh
from fea_engine.mesh_optimization import (
    split_quads_to_tri3, make_quality_criterion, make_zz1_criterion,
)

mat = Material(E=2.1e11, nu=0.3)
mesh = split_quads_to_tri3(rectangle_mesh(2.0, 1.0, 8, 4))
mesh, hist = optimize_mesh(
    mesh, make_quality_criterion(quality=0.8, ratio=0.85), max_iter=8
)

def setup(fs, mesh):
    fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
    fs.add_nodal_force(mesh.nodes_on_line(0, 2.0), 1, -1.0e4)

mesh, hist = optimize_mesh(
    mesh, make_zz1_criterion(setup, D_plane_stress(mat), threshold=0.03),
    max_iter=5, fraction=0.3,
)
```

`zz1_error` is `|W - W*| / W` with `W` from the raw CST stress and `W*`
from the nodally recovered field (Zienkiewicz & Zhu 1987 recovery, already
in `adaptivity.py`). It is close to the *square* of the relative error; `make_zz_criterion`
tests the error itself (`threshold=0.05` means 5 %). New nodes are edge midpoints. **On a curved outline**
pass `boundary=arc_boundary([(center, radius)])` to `optimize_mesh`, `adaptive_refine_solve` or
`refine_triangle_mesh_longest_edge`; otherwise the refined mesh keeps the corners of the first polygon and the
stress there grows without limit. To improve only the shape of triangles, call `swap_edges(mesh)` first. Nested gallery:
`fea_engine/examples/gallery/mesh_optimization/` (`mesh_optim0` quality,
`mesh_optim1` L-bracket, `mesh_optim2` cantilever, `mesh_optim3` plate
with a hole). To rebuild the local HTML index, run `python build_html.py` in that folder.

<a id="s-19"></a>

## 🔥 Differentiability and GPU backends

Two different torch options sit next to the static solve. `method="autograd"` asks an element that implements it for an exact tangent. Separately, the two transient drivers below accept `backend="torch"` for the Newton linear solve only; the residual and the tangent are still assembled in NumPy. Neither option means that the whole nonlinear analysis runs on the GPU.

```python
# exact AD tangent instead of finite-difference/complex-step (accuracy, not speed)
solve_nonlinear_static(sys, mat, method="autograd")          # Tet4NeoHookean
tangent_stiffness(..., method="autograd")                    # Shell4MITCCorotational, iter_state=None only

# GPU dispatch for the Newton solve's linear system, same signature as solve_static's own:
solve_nonlinear_transient(sys, mat, load, T_total, dt, backend="torch", device="cuda")
solve_transient_displacement_control(sys, mat, control_dof, u_target, backend="torch", device="cuda")
```

The agreement figures below are from the project's torch test record: `method="autograd"` agreed with the finite-difference and complex-step tangents to within `1.25e-16` relative on the shell case, and `backend="torch"` agreed with `backend="scipy"` to about `1e-9` relative on a linear-limit transient and about `1e-6` relative on a nonlinear one. A static solve of the Quickstart plate with `backend="torch"` on CPU and on a GTX 1050 agreed with SciPy to about `1e-17`. Every unrecognised `method` or `backend` value raises `ValueError` immediately, and `backend="torch"` with torch unavailable fails at the call. Reproduce the tangent and transient record with `pytest tests/test_torch_autograd_tangent_stiffness.py tests/test_torch_transient_backend.py tests/test_torch_shell_autograd_tangent.py -v`.

**`rom_engine`'s differentiable-correction layer** (torch-gated,
research-grade — see "Advanced Capabilities" below) builds on this same
switch: a trainable additive correction term inserted into an
equilibrium residual, calibrated either through an adjoint
(implicit-differentiation) backward pass or explicit residual
minimization.

<a id="s-20"></a>

## 🧩 ROM: linear workflow (FOM → POD → Galerkin → optional affine sweep)

This is the pattern to learn first for `rom_engine` — everything else
either specializes it (frequency-domain, nonlinear) or complements it
(non-intrusive identification). Three stages:

1. **Offline, once:** run a handful of full-order solves ("snapshots")
   spanning the parameter/load range you care about, extract a POD
   basis that captures how the structure actually deforms.
2. **Offline, once:** project the full-order operators onto that basis
   (Galerkin projection — for a single fixed model; affine
   decomposition — if the model varies with a parameter you want to
   sweep).
3. **Online, many times:** solve the tiny reduced system instead of the
   full one, as many times as a design study needs.

### A minimal single-model example

```python
import numpy as np
from fea_engine import Material, D_plane_stress, Quad4PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh
from rom_engine import PodBasis, GalerkinROM

# ---- 1. Full-order model (fea_engine) ----
mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
mesh = rectangle_mesh(Lx=0.4, Ly=0.2, nx=24, ny=12)
sys = FESystem(mesh, Quad4PlaneStress(), thickness=0.02)
sys.assemble_stiffness(D_plane_stress(mat), thickness=0.02)
sys.fix_dofs(mesh.nodes_on_line(axis=0, value=0.0), [0, 1])
sys.assemble_mass(mat.rho * np.eye(2))

# ---- 2. Snapshots: a handful of static solves at varied load patterns ----
tip = mesh.nodes_on_line(axis=0, value=0.4)
rng = np.random.default_rng(0)
snaps = np.zeros((sys.n_dof, 8))
for i in range(8):
    sys.F[:] = 0.0
    sys.add_nodal_force(tip, dof_index=1, total_force=-20000.0 * rng.uniform(0.5, 1.5))
    sys.add_nodal_force(tip, dof_index=0, total_force=20000.0 * rng.uniform(-1.0, 1.0))
    snaps[:, i] = sys.solve_static()

# ---- 3. POD basis + Galerkin-reduced model ----
basis = PodBasis().fit(snaps, n_modes=2, M=sys.M)     # mass-weighted (physically correct for mixed DOF)
rom = GalerkinROM(basis).reduce_system(sys.K, M=sys.M, F=sys.F)

x_full, q_reduced = rom.solve_static()                 # x_full has the SAME shape as sys.solve_static()
freq_hz, modes_full, modes_reduced = rom.solve_modal()
```

The transverse and the axial load vary independently, so the eight snapshots
contain two independent shapes and two modes reproduce them:
`basis.energy_captured()` is 1, and `x_full` agrees with
`sys.solve_static()` for the same load to rounding.

The number of modes must not exceed the number of independent snapshot
shapes. If only the size of one load changed, all snapshots of this linear
model would be multiples of each other. Every mode after the first would then
be rounding noise, and a reduced model with such modes gives wrong
displacements and frequencies. `basis.singular_values` shows the limit: modes
whose singular value is near machine precision, relative to the first, should
be dropped.

### Partitioned POD: separate bases per domain and per regime

When one part of the model behaves differently from the rest (a damaged band against an elastic matrix, a contact
zone against the bulk) or the response passes through distinct regimes (elastic, then inelastic), a single POD lets
the dominant part crowd out the other. `PartitionedPodBasis` splits the snapshot matrix by rows into domains and by
columns into regimes, as in Oliver et al. (2017), Section 3.2.2: for each domain, each regime's snapshots (in the
given order) are first stripped of what the earlier regimes' basis already spans and then reduced by SVD. The result
is one orthonormal basis, block-diagonal over the domains, usable wherever a `PodBasis` is.

```python
from rom_engine import PartitionedPodBasis, GalerkinROM

pb = PartitionedPodBasis().fit(
    X,                                                    # (n_rows, n_snapshots)
    domains={"bulk": bulk_dofs, "band": band_dofs},       # disjoint row sets (indices or masks)
    regimes={"elastic": elastic_cols, "inelastic": inelastic_cols},   # in this order
    energy_threshold={"elastic": 1 - 1e-10, "inelastic": 0.9999},     # per block; keys (domain, regime), domain or regime
    weights=None)                                         # optional positive per-row weights (e.g. Gauss volumes)
print(pb.summary())                                       # modes, captured energy, projected fraction per block
rom = GalerkinROM(pb)
```

A regime already spanned by earlier regimes adds no modes (its projected fraction is near zero). A full mass matrix
would couple the domains and is not accepted (use `PodBasis(M=...)` instead); a diagonal weight vector is. The order of
the regimes and the choice of partition are the user's: the class does not choose them. Tests:
`rom_engine/tests/test_partitioned_pod.py` (6).

### The parametric case: affine decomposition for fast sweeps

When the stiffness (or mass) matrix is a **linear combination of a
parameter**, `K(mu) = theta_1(mu)*K_1 + theta_2(mu)*K_2 + ...`, you can
project the *components* once and reassemble cheaply online for every
new `mu` — this is what makes many-query problems (design studies,
sensitivity sweeps, uncertainty quantification) fast.
`rom_engine/examples/two_region_beam_rom.py` is a complete, runnable
version of this — a cantilever beam split into two regions with
independent bending rigidities `EI_1`, `EI_2`:

```python
from fea_engine.mesh import MultiBlockMesh
from fea_engine.geometry import generate_mesh
from fea_engine.solver import FESystem
from fea_engine import elements
from rom_engine import PodBasis, GalerkinROM, AffineDecomposition

mesh = generate_mesh(dim=1, L=1.0, n=120)
half = 60
blocks = {"region1": mesh.elements[:half], "region2": mesh.elements[half:]}
mb_mesh = MultiBlockMesh(nodes=mesh.nodes, blocks=blocks, dim=mesh.dim)
elem_map = {"region1": elements.Beam2DEulerBernoulli(), "region2": elements.Beam2DEulerBernoulli()}

def assemble(EI1, EI2):
    s = FESystem(mb_mesh, elem_map)
    s.assemble_stiffness({"region1": EI1, "region2": EI2})
    s.fix_dofs([0], [0, 1])
    return s

K1 = assemble(1.0, 0.0).K     # unit-rigidity contribution from region 1
K2 = assemble(0.0, 1.0).K     # unit-rigidity contribution from region 2

# ... build a POD `basis` from static-solve snapshots at varied (EI1, EI2), as above ...

affine = AffineDecomposition([K1, K2], theta_func=lambda mu: [mu[0], mu[1]]).project(basis.V)

# online: as many (EI1, EI2) queries as you like, each a tiny reduced solve
for EI1, EI2 in many_parameter_draws:
    K_r = affine.assemble_reduced((EI1, EI2))
    q = np.linalg.solve(K_r, GalerkinROM(basis).project_vector(F_full))
    x_rom = basis.V @ q
```

Actually running `two_region_beam_rom.py` end to end (120-element beam,
10 training snapshots, 10-mode basis) gives, verified live:

```text
POD basis: 10 modes, energy captured = 1.000000
max relative tip-deflection error over 8 held-out (EI1, EI2) points: 1.51e-03
500-point sweep: full-order = 7908.41 ms, reduced-order = 27.56 ms → 287.0x speedup
```

The held-out tip error stayed at 1.51e-3 and the online 500-point sweep was about 287 times faster than reassembling and solving the full model. The milliseconds will differ on another machine. The held-out error is the accuracy check. Training energy captured on the snapshots used to build the basis is a separate quantity.

<a id="s-21"></a>

## 🧩 ROM: frequency-domain and certified bounds

`A(omega) = -omega^2*M + i*omega*C + K` is exactly an affine-in-`omega`
system, so `FrequencyROM` is `affine.py` + `galerkin.py` composed for
you, with a convenience constructor:

```python
from rom_engine import FrequencyROM

rom_freq = FrequencyROM.from_MCK(sys.M, sys.K, basis, rayleigh=(alpha, beta))   # or C=C_matrix
response = rom_freq.frequency_response(omega_array, sys.F)   # (n_omega, n_dof) complex
```

`basis` can be a `PodBasis` or a plain `(n_dof, n_modes)` array — a
*modal* basis (from `sys.solve_modal()`) or a basis built from **POD on
FRF snapshots** both work; `build_pod_basis_from_frf_snapshots()` is
provided for the latter. `FrequencyROM` is validated against
`fea_engine`'s own `solve_harmonic()`/`solve_frequency_sweep()` both
near resonance (the numerically hard case) and off it.

**Adaptive (greedy) training**, instead of a fixed frequency grid —
spend full-order solves where the current basis is weakest:

```python
from rom_engine import greedy_train_frequency_basis
basis, history = greedy_train_frequency_basis(
    candidate_omegas, sys.M, sys.K, sys.F, rayleigh=(alpha, beta), max_modes=20)
```

**A genuinely certified error bound** (not just an estimate), useful
near a reference frequency of interest:

```python
from rom_engine import SingularValueLowerBound, certified_error_bound
scm = SingularValueLowerBound.from_affine(rom_freq.affine)
scm.add_reference(omega_of_interest)                                   # offline, one SVD
bound = certified_error_bound(rom_freq, scm, omega_of_interest, sys.F)  # online, cheap
```
This bound is honestly weaker near resonance than away from it (a
mathematical property of the underlying method, documented in `scm.py`
— read that module's docstring before leaning on it far from your
reference point).

<a id="s-22"></a>

## 🧩 ROM: classical structural-dynamics / systems-and-control MOR

Four more methods, added to reproduce Besselink et al. (2013)'s own
head-to-head comparison of model-reduction techniques from structural
dynamics, numerical mathematics, and systems and control — see
`rom_engine/docs/classical_mor_roadmap.md` for the full design
rationale. Numbers below are from a live run against a real 20-element
`fea_engine` damped cantilever.

**Mode acceleration and modal truncation augmentation** — cheap,
closed-form fixes for plain mode displacement's static-load blind spot,
using one extra full-order static solve:

```python
from rom_engine import mode_acceleration_correction, mode_acceleration_response, augmented_basis

rom = GalerkinROM(basis).reduce_system(K, F=F)   # basis: e.g. 3 undamped modes
x_md, eta = rom.solve_static()                    # plain mode displacement

q_cor = mode_acceleration_correction(K, basis, F)
x_ma = mode_acceleration_response(basis, eta, q_cor)   # mode acceleration

Psi = augmented_basis(basis, q_cor, M=M)          # fold correction INTO the basis
x_aug, _ = GalerkinROM(Psi).reduce_system(K, F=F).solve_static()
```

With only 3 modes kept, plain mode displacement's relative error against
the exact static solve was `6.18e-03`; mode acceleration and modal
truncation augmentation both reproduced the exact solution to machine
precision (`0.0` and `2.44e-12` respectively) — an algebraic identity
for the load the correction was built from, not an approximation that
happens to be more accurate.

**Krylov-subspace moment matching** — matches the transfer function's
Taylor moments exactly at an expansion point `s0`, for a general
`(M,C,K,B,Cout)` input/output port:

```python
from rom_engine import KrylovROM

rom_mm = KrylovROM.from_MCK(M, K, B, Cout, C=C, s0=0.0, k=5)             # one-sided
rom_mm2 = KrylovROM.from_MCK(M, K, B, Cout, C=C, s0=0.0, k=5, two_sided=True)  # Petrov-Galerkin

H = rom_mm.frequency_response(omega_array)   # complex H(i*omega) at the port
rom_mm.is_stable()                           # NOT guaranteed -- check, don't assume
```

At `k=5` on the cantilever's tip-force/tip-displacement port, far from
`s0=0`, one-sided moment matching had mean relative error `1.53e-01`;
two-sided (matching roughly twice as many moments at the same order) cut
that to `1.15e-02` — a real improvement, though its size varies with `k`
(see `krylov.py`'s own module docstring).

**Balanced truncation** — the one method that stays accurate across the
*whole* frequency range because it uses where the ports are, with a
genuine a priori error bound:

```python
from rom_engine import BalancedTruncationROM

# modally pre-truncate a finely-meshed FE model first (see
# balanced_truncation.py's module docstring for why)
rom_bt = BalancedTruncationROM.from_MCK(M_reduced, K_reduced, B, Cout, C=C_reduced, r=10)

rom_bt.frequency_response(omega_array)
rom_bt.is_stable()                # a THEOREM for balanced truncation
rom_bt.h_infinity_error_bound()   # a real, checked a priori worst-case bound
```

Pre-truncated to 15 modes then balanced down to `r=10` states, this ROM
stayed under `2.35e-03` max relative error across a `1`–`1500` rad/s
sweep, with a computed H-infinity bound of `2.34e-09` (the raw, absolute
worst-case bound — genuinely dominates the observed absolute error,
checked directly in `test_balanced_truncation.py`) and
`is_stable() == True`, as guaranteed.

`from_MCK` also takes `backend="numpy"` (default) / `backend="torch"` +
`device=` — accelerates the two dense
Lyapunov solves plus the balancing SVD this method's own compute is
dominated by (no native torch Lyapunov solver exists, so
`torch_linalg.py` uses the classical Kronecker-sum vectorization
instead of SciPy's Bartels-Stewart; cross-validated to machine precision
before any torch code was written). Same `backend=`/`device=` on
`SingularPerturbationROM`/`FrequencyWeightedBalancedTruncationROM`/
`hankel_norm.OptimalHankelNormROM`'s own `from_MCK`. With PyTorch installed, 21/21 then 13/13 tests passed. See `rom_engine/tests/test_balanced_truncation.py` for the comparison.
`krylov.py`/`loewner.py` are NOT ported — both already operate on
systems too small for a GPU to help (see `torch_linalg.py`'s own module
docstring).

<a id="s-23"></a>

## 🧩 ROM: non-intrusive identification (no `M`/`C`/`K` required)

`LoewnerROM` identifies modal parameters (frequencies, damping ratios,
mode shapes) from **sampled complex frequency-response data alone** —
useful for experimental data, or for treating a solver as a black box:

```python
from rom_engine import LoewnerROM, screen_physical_modes

rom_id = LoewnerROM.fit(omega_alpha, omega_beta, x_alpha, x_beta)
print(rom_id.f, rom_id.eta)      # identified natural frequencies [Hz], damping ratios
mode_shapes = rom_id.reconstruct_mode_shapes(X_beta_multi, omega_beta=omega_beta)

# cross-check many random ROMs, keep only recurring (physical, not numerical-artifact) modes:
physical = screen_physical_modes(freq_pool, x_pool, fmin, fmax, rng=np.random.default_rng(0))
```

Validated against both a synthetic mass-spring fixture and two real
structural models (a `fea_engine` damped cantilever, and an 867-DOF
plate model matching a published benchmark) — see
`rom_engine/examples/plate_modal_identification.py` and
`mode_shape_vibration_recovery.py`.

<a id="s-24"></a>

## 🧩 ROM: nonlinear structural ROMs

For geometrically nonlinear structures (large-deflection beams/plates),
`rom_engine` combines an intrusive linear modal basis with a
non-intrusive, black-box regression of the nonlinear reduced restoring
force — two families, both fit from sampled training data generated by
running your own `fea_engine` nonlinear solver a modest number of times:

```python
from rom_engine import MultiFidelitySurrogate, AppliedLoadStrategy, PolynomialModalROM

# MFS-NLROM family: RBF surrogate of F_nl(q_l)
strategy = AppliedLoadStrategy(target_fracs=(0.3, 2.0), reference_scale=thickness,
                                n_samples=40, rng=np.random.default_rng(0))
q_l, q_nl, F_nl = strategy.generate(V, M_ff, basis_freqs_hz, mode_shape_peaks, fom_solver)
surrogate = MultiFidelitySurrogate(kernel="cubic").fit(q_l, F_nl)
F_nl_pred = surrogate.predict(q_l_new)         # closed-form, no Newton-Raphson
J = surrogate.jacobian(q_l_new)                # analytic dF_nl/dq_l

# ICE/Shi-Mei family: Nash-form polynomial fit against q_nl, Newton solve
poly_rom = PolynomialModalROM(n_modes=len(basis_freqs_hz)).fit(q_nl, F_nl)
q_solution, converged = poly_rom.predict(F_ext=F_ext, Lambda=Lambda)
```

`fom_solver` is a callable **you** supply — it's typically a thin
wrapper around `fea_engine.nonlinear_solver.solve_nonlinear_static()` or
`solve_nonlinear_transient()` on your model, which is exactly how
`rom_engine`'s own tests build it (see `tests/fea_fixtures.py` and
`tests/test_nonlinear_rom_fea.py` for a complete, real example against a
clamped-clamped `Beam2DCorotational` beam).

**A third option, `NeuralSurrogate`** — same role and
`fit()`/`predict()`/`jacobian()` contract as `MultiFidelitySurrogate`
above (a genuine drop-in: it consumes the identical `(q_l_samples,
F_nl_samples)` data any `TrainingStrategy` already produces), but a
small `torch.nn` MLP in place of the RBF interpolant. Worth reaching for
once your training set is large enough that RBF's `(N, N)` kernel matrix
(revisited and re-solved in full on every `fit()`) becomes the
bottleneck — an MLP's training cost is `O(N)` per epoch instead:

```python
from rom_engine import NeuralSurrogate

surrogate = NeuralSurrogate(n_modes=len(basis_freqs_hz), hidden_sizes=(32, 32),
                             activation="tanh", n_epochs=2000, seed=0)
surrogate.fit(q_l, F_nl)
F_nl_pred = surrogate.predict(q_l_new)
J = surrogate.jacobian(q_l_new)          # torch.autograd.grad, row by row
```

This needs the optional `torch` dependency (Installation's notes apply here too). The `NeuralSurrogate` figures below come from the torch-gated tests. The plain-NumPy normalization helpers (`_fit_normalization`/`_normalize`/`_denormalize`) pass 3 tests with no torch. `neural_surrogate_ensemble()` trains several `NeuralSurrogate` instances from different random seeds and returns a nonzero predictive spread across those members. `pytest tests/test_nonlinear_rom.py tests/test_nonlinear_rom_fea.py` passed with PyTorch installed (71 tests).

Once you have a surrogate, two more pieces close the loop:

```python
from rom_engine import integrate_newmark_surrogate, HarmonicBalanceSystem, solve_nnm_backbone

# reduced nonlinear time integration -- entirely Newton-free
t, q_nl_hist, q_l_hist, F_nl_hist = integrate_newmark_surrogate(
    Lambda, C_r, surrogate, F_ext=0.0, q0=q_nl0, qdot0=np.zeros_like(q_nl0),
    dt=dt, n_steps=n_steps, domain="q_l")

# nonlinear normal mode (NNM) backbone: frequency vs. amplitude for the
# unforced, undamped periodic-orbit family of a given mode
hb = HarmonicBalanceSystem(Lambda, n_harmonics=5)
amplitudes, omegas, Z_hist, converged = solve_nnm_backbone(
    hb, surrogate, q_amplitude_range=(a_min, a_max), n_points=20, domain="q_l", master_mode=0)
```

Both were validated against a real `fea_engine` clamped-clamped
`Beam2DCorotational` model — a free-decay run for the time-integration
path, and a backbone measured independently via time-integration + FFT
period for the NNM path (`test_nonlinear_dynamics_fea.py`,
`test_nnm_fea.py`).

<a id="s-24-thin"></a>

### Thin shells: exact membrane condensation, closed-form STEP and output-oriented modes

For a von Kármán or Marguerre structure (for example a `Quad4Marguerre` panel), three modules build a nonlinear
reduced model from static and linear operations only, with no transient training:

- **`ExactMembraneCondensation`** keeps only transverse coordinates `t = T eta`. The in-plane internal force of these
  models is affine in the in-plane DOFs, so in-plane equilibrium is solved exactly by one linear solve,
  `a*(eta) = -K_aa^-1 f_a(0, T eta)`. `force(eta)` is the exactly condensed reduced force, `K_red` the Schur
  complement and `M_red` includes the kinetic energy of the linearly slaved in-plane field (`Z^T M_aa Z`), which
  restores the linear frequencies that static condensation alone raises slightly.
- **`exact_cubic_step`** identifies that reduced force, which is then exactly cubic, from enforced displacements in
  closed form: one force evaluation per polynomial term (singles, pairs, triples), no sampling design and no least
  squares. It returns a `PolynomialModalROM`, so the time integrators and backbone tools above accept it.
- **`output_mode_selection`** chooses which vibration modes to keep for a LOCAL output such as a patch strain. A
  library of local load shapes gives each mode's contribution to the output, `A_il = (g . phi_i)(phi_i^T M u_l)`;
  modes are ranked by it and added in blocks until a library statistic of the missed output signal (the long-window
  RMS of what the omitted modes carry, in percent) meets a threshold.

```python
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from rom_engine import (ExactMembraneCondensation, exact_cubic_step, heldout_error,
                        linear_output_gradient, output_contributions, select_mode_count)

# K (sparse), M, f_int(u) on the free DOFs of a clamped curved Quad4Marguerre panel (see "Geometrically nonlinear
# shallow shells"); `free` holds the free global DOF numbers, h the thickness
w2, phi = eigh(K.toarray(), M)

# exact gradient of the output (e.g. top-surface e_yy averaged over a patch; e_yy(U) maps (m, n_free) -> (m,))
g = linear_output_gradient(e_yy, len(free), batched=True)

# library of local unit loads -> linear static shapes -> mode count for the output
shapes = splu(K.tocsc()).solve(local_loads)                     # (n_free, n_library)
A = output_contributions(phi[:, :120], M, g, shapes)
size, keep, table = select_mode_count(A, n_base=20, threshold=2.0, statistic=90, block=4)

# exact condensation of the in-plane DOFs and the closed-form cubic force
cond = ExactMembraneCondensation(K, M, f_int, inplane=(free % 5) < 2, basis=phi[:, keep])
scales = h / np.abs(cond.T).max(axis=0)
force_model = exact_cubic_step(cond.force, cond.K_red, scales)  # PolynomialModalROM of F_nl = F - K_red eta
print(heldout_error(force_model, cond.force, cond.K_red, scales))
```

On a 12 x 12 clamped cylindrical panel with nine local loads, this kept 32 modes (20 lowest plus 12 ranked) and the
identified cubic reproduced the condensed force to 3.5e-13 on held-out states (6,512 force evaluations, about 15 s in
all). The mode-selection measure is linear: it detects what part of a start shape's output a basis cannot carry, not
nonlinear coupling, and its threshold is a modelling choice to calibrate on development cases and then fix. Residual
load-dependent Ritz vectors are not a substitute for the ranked modes: they represent a local start shape but carry
its dynamics at Ritz frequencies that mix many true modes. Tests: `rom_engine/tests/test_membrane_condensation.py`
(5, on a curved `Quad4Marguerre` panel), `test_exact_step.py` (4), `test_output_mode_selection.py` (4).

<a id="s-24-diagnostics"></a>

### Why is a nonlinear ROM inaccurate? Basis versus force error

When a surrogate-force ROM (ICE, STEP, RBF, a fitted polynomial) misses a full-order trajectory, the cause can be the
basis, the reduced dynamics, or the fitted force. `decompose_rom_error` separates them by running, from the same
reduced initial state and with the same integrator, the exact projected-force ROM (`IntrusiveNonlinearROM`, force
`V^T f_int(V q)`) and the surrogate ROM (`SurrogateForceROM`, force `K_r q + F_nl(q)`):

    u_FE - u_S = (u_FE - V q_FE)   representability   (q_FE = mass-weighted projection of the reference)
               + (V q_FE - u_G)    Galerkin dynamics
               + (u_G - u_S)       force approximation

```python
from rom_engine import IntrusiveNonlinearROM, decompose_rom_error, exact_cubic_step

g = IntrusiveNonlinearROM(V, M, C, f_int, load_fn, tangent_fn=tangent)        # exact projected force
model = exact_cubic_step(g.reduced_internal_force, g.K_r, scales)           # or any fitted reduced force model
dec = decompose_rom_error(g, model, u_fe, dt, integrator="newton_newmark")  # u_fe: (T, n_dof) at t = k dt
print(dec.summary())             # relative RMS / max of each component, identity residual
dec.modal_rms["force"]           # per-coordinate force error, normalised by max |q_FE,i|
```

If the force component is small compared with the others, a better force model cannot help and the basis has to
change; if representability dominates, no reduced dynamics on that basis can help. The three parts add up exactly
(also for any output passed as `output_fn`), but their norms do not: only the mass-norm relation
`||total||^2 = ||representability||^2 + ||in-span||^2` holds, and the split of the in-span part into dynamics and force
depends on the path (the force error is measured along the exact-force trajectory). The surrogate must use the reduced
coordinates of the same basis `V`. One diagnostic run costs as much as the exact-force ROM. Tests:
`rom_engine/tests/test_rom_diagnostics.py` (7).

`rom_engine` also includes a family of newer, neural-operator-informed
reduced-dynamics routes built the same way — trajectory-level,
torch-gated, and generalizing across excitation shape, mesh resolution,
or physical parameter rather than a single instantaneous state. They are
deliberately out of scope for this everyday-usage guide; see
`fea_engine_rom_engine_coupling.html` in this same folder for the full,
general-purpose explanation of every ROM formulation route in the
package (including these), and `rom_engine/README.md` for the module-
level API.

<a id="rom-newer-tools"></a>

## 🧩 ROM: hyper-reduction, substructuring, linear transients and validation

Four newer `rom_engine` modules; all are validated against real `fea_engine` models in their own test files.

**Hyper-reduction (`hyper_reduction.py`).** `IntrusiveNonlinearROM` still calls the full-order internal force at every step. ECSW replaces that by a weighted sum over a few elements chosen offline:

```python
from rom_engine import ECSW, HyperReducedNonlinearROM

# V: basis (n_dof x r), training_states: columns V @ q at the amplitudes you expect,
# elem_dofs[e]: global DOFs of element e, elem_force_fn(e, u_local): its internal force
ecsw = ECSW.fit(V, training_states, elem_dofs, elem_force_fn, elem_tangent_fn, tol=1e-4)
rom = HyperReducedNonlinearROM(V, M, C, load_fn, K0_full, ecsw)   # K0_full: zero-state tangent, used once
t, q, qdot = rom.integrate_rk4(q0, qdot0, dt, n_steps)             # same integrators as IntrusiveNonlinearROM
```

On a 40-element nonlinear `Beam2DCorotational` (3 modes, 60 training states), ECSW kept 16 of 40 elements, matched the full reduced force to about 3e-5 on held-out states, and a 300-step RK4 trajectory agreed with the full intrusive ROM to 1.1e-5. The force evaluation was about 3x faster; end to end the run was only about 1.4x faster on this small model, so expect the benefit to appear on larger meshes. `DEIM`, `deim_indices()`, `qdeim_indices()` and `gappy_reconstruct()` are available when you can only evaluate a force vector at selected DOFs rather than per element. Check any hyper-reduced model on held-out states (`reduced_force_error()`): outside the training range the error can grow quickly.

**Component mode synthesis (`cms.py`).** Reduce substructures separately and join them at their interface DOFs:

```python
from rom_engine import craig_bampton, couple

left = craig_bampton(K_left, M_left, interface_dofs_left, n_modes=10)
right = craig_bampton(K_right, M_right, interface_dofs_right, n_modes=10)
joined = couple([left, right], [[0, 1], [0, 1]])        # global interface index for each interface DOF
freq_hz, shapes = joined.solve_modal(5)
u_left = joined.expand(0, shapes[:, 0])                   # full-order shape of substructure 0
```

For a clamped-clamped beam split in two, keeping all fixed-interface modes reproduces the full model's frequencies (error about 1e-9 relative to the first frequency); with 5 modes per half the error is about 8e-3 and with 10 about 4e-4. `guyan()` (static condensation) is exact for static loads on the kept DOFs but misses internal dynamics, so prefer Craig-Bampton for vibration.

<a id="s-roh-pfm"></a>
**Reduced-order homogenization with a matrix phase field (`roh_phase_field.py`).** A few partitions of a periodic unit cell carry a piecewise-constant eigenstrain. The influence of each unit eigenstrain is computed once from the cell's periodic operators. Online, only those partition averages are unknown. The matrix partitions follow AT1 or AT2; the fibres stay elastic. This is Fish's eigendeformation ROH with Liu & Yuan's matrix phase field. Damage is **uniform inside a partition**. Extra matrix partitions (`split_matrix_partitions`) are the reduced spatial resolution. `ell` sets the homogeneous strength of the matrix law, not a resolved process-zone width. The library does not import `fea_engine`; pass a solved `UnitCell` (or anything with the same operators).

```python
# Units: GPa and mm
import numpy as np
from fea_engine import Material, UnitCell, fibre_cell_mesh, orthotropic_solid
from rom_engine import ROHPhaseFieldCell, split_matrix_partitions

epoxy = Material(3.5, 0.35)                                              # GPa, mm
carbon = orthotropic_solid(230, 15, 15, 15, 15, 5.7, 0.2, 0.2, 0.3, axis="z")
mesh, phase = fibre_cell_mesh(0.5, "square", h=0.28, quadratic=False)
cell = UnitCell(mesh, [epoxy, carbon], phase)
cell.solve()
part = split_matrix_partitions(mesh, phase, n_matrix=4)
ply = ROHPhaseFieldCell.from_cell(cell, Gc=1e-4, ell=0.05, partition=part, model="AT1")
E = np.full(6, np.nan)
E[0] = 0.03
E[3] = E[4] = E[5] = 0.0
ply.step(E, stress=np.zeros(6))
print(ply.stress[0], ply.damage[ply.damaging].mean())
```

| Check | Result |
|---|---|
| Homogeneous epoxy cell vs closed-form AT1/AT2 (`analytic_homogeneous_response`) | equal to rounding |
| Elastic `C_eff` vs `UnitCell.solve` | equal to rounding |
| Unloading | damage does not heal |
| Hydrostatic compression, Amor split | no damage |
| Transverse tension of a square fibre cell | matrix damages, fibres do not |

Limits: periodic cells; matrix damage only; no resolved crack path, no fibre breaking, no interface debonding. The online problem is a dense system of size `(n_partitions × n_strain)`.

![Homogeneous AT2, matrix damage in a fibre cell, ply softening](rom_engine/examples/gallery/rom_08_roh_phase_field.png)

**Linear time histories (`linear_dynamics.py`).** `newmark_linear(M, C, K, load, dt, n_steps)` (one factorisation, second order), `modal_superposition(K, M, load, dt, n_steps, n_modes, rayleigh=(a, b))` (each mode integrated exactly for a load that is linear between samples) and `galerkin_transient(rom, load, dt, n_steps, C=C)` for a `GalerkinROM`.

**One validation report (`validation.py`).**

```python
from rom_engine import validate_rom, convergence_study, select_basis_size

report = validate_rom(rom_predict, fom_predict, held_out_inputs, tol=1e-3)
print(report.summary())     # mean / max error, timing, speed-up, PASS or FAIL
study = convergence_study(lambda r: build_predictor(r), [2, 4, 8, 16], fom_predict, held_out_inputs)
r = select_basis_size(study, 1e-3)     # smallest tested size meeting the tolerance, or None
```

The report is only as meaningful as its test inputs: use inputs that were not used for training, and include a few outside the training range.

**Designing a hyper-reduced model (`validation.py`, after Oliver et al. 2017, Section 5).** Before building a reduced
model, `apriori_projection_error` gives the per-snapshot projection error of a basis against its size (maximum over
the snapshots, optionally per row block), and `hyper_reduction_curve` the number of selected points and the training
residual of ECSW (or any solver with the signature `solver(G, b, tol) -> (w, info)`) against the tolerance. After
building it, `convergence_study(..., timing=True)` records error and speed-up against the mode count, or against the
point count with the modes fixed; `norm="rel_time"` uses the time-integrated error
`int ||y_rom - y_ref|| dt / int ||y_ref|| dt`. `plateau_size` finds the size from which the error stays within 10 % of
its smallest tested value (the paper's "Optimal Quadrature Number"), and `design_abacus` chains the two: admissible
error to mode count, then to point count and expected speed-up.

```python
from rom_engine import (apriori_projection_error, hyper_reduction_curve, convergence_study, design_abacus,
                        ecsw_training_matrix)

prior = apriori_projection_error(X, pod, sizes=[5, 10, 20, 40], rows={"band": band_dofs})
G, b = ecsw_training_matrix(V, snapshots, elem_dofs, elem_force_fn)
hr = hyper_reduction_curve(G, b, tolerances=[1e-2, 1e-3, 1e-4])            # n_points, residual per tolerance
modes = convergence_study(build_rom, [10, 20, 40], fom_predict, tests, norm="rel_time")
points = {40: convergence_study(lambda n: build_hrom(40, n), [50, 100, 200, 400], fom_predict, tests,
                                norm="rel_time", timing=True)}
design = design_abacus(modes, points, tol=0.02)    # n_modes, n_points, error, speedup, plateau
```

All selections come from the tested grids only (nothing is extrapolated), and the a-priori errors describe the
training set, not unseen inputs. Tests: `rom_engine/tests/test_model_design.py` (6).

### Empirical cubature at integration points

Use `cubature_weights` to integrate scalar functionals or stacked force components.
Each row of `G` contains a sampled integrand across the same candidate points.
Supply the original positive integration weights `W` separately, including the
Jacobian. For a panel the measure is projected area. The returned weights
replace `W` and already include the measure.

```python
from functools import partial
import numpy as np
from rom_engine import cubature_weights, hyper_reduction_curve

x, W = np.polynomial.legendre.leggauss(24)
G = x[None, :] ** np.arange(6)[:, None]
w, info = cubature_weights(G, weights=W, tol=1e-12)
np.testing.assert_allclose(G @ w, G @ W, atol=1e-12)
curve = hyper_reduction_curve(G, G @ W, [0.5, 0.1, 1e-12],
                              solver=partial(cubature_weights, weights=W))
```

The solver follows [Hernández, Caicedo & Ferrer (2017), section 4](https://doi.org/10.1016/j.cma.2016.10.022).
It computes a weighted SVD of centered samples, appends a constant
constraint and selects points by normalized residual correlation. It switches
to nonnegative least squares when an unrestricted fit gives a negative weight.
With p independent centered modes, a full-rank positive rule at p+1 points
integrates the retained space to roundoff. Symmetry can allow fewer points.
The implementation normalizes the measure during selection and rescales the
final rule to preserve volume even when stopped early. `tol` applies to the
augmented system before rescaling. Check `info["moment_residual"]` afterwards
and `info["residual"]` for error on the original training samples.
Truncating with `n_modes` or limiting `max_points` can leave training error.

The selector updates a thin QR factorization as points enter and leave.
It solves a triangular system after each change and falls back to a full
nonnegative fit if a removed point violates the optimality condition.
`info["qr_orthogonality"]` measures the final infinity norm of QᵀQ − I.
`info["min_relative_pivot"]` tracks the smallest fraction of a new column
orthogonal to the selected span. A small value warns of near dependence.

To reproduce the 24 × 24 selector comparison, set `QR_BENCH=1` in the
environment and run `python rom_engine/examples/cubature_scaling_scan.py 24 8 16`
and `python rom_engine/examples/cubature_scaling_scan.py 24 6 32`. The
benchmark uses identical moment matrices for incremental QR and the original
full refit. Its timings exclude training, SVD, diagnostics and online evaluation.

The 48 × 48 retrospective panel check uses the [bundled model inputs](rom_engine/examples/data/cubature_panel/README.md). Run from the repository root with both packages installed.

```powershell
python rom_engine/examples/cubature_release_panel.py cubature_release_results.json
```

The ranked16 condensed basis has 56 coordinates. Sampling nonlinear transverse
force densities at 897 of 9,216 points while retaining the exact linear part
met the 1% patch-strain target on all 16 releases. The worst normalized RMS
error was 0.839% on R14. The time integrator used the sampled rule's cubic
polynomial. A separate [online comparison](rom_engine/examples/cubature_online.md)
evaluated the selected points during integration. The polynomial was faster
on R14 alone, and direct evaluation was faster when integrating 16 releases
together. The smallest tested passing rule had 673 points. At 785 points
the median error fell from 0.411% to 0.195%. These are retrospective results
on the releases used to explore the basis.

For a Marguerre panel use element coordinates `coords` of shape (E,4,3),
the constitutive tuple `D`, an (E,20) global DOF map `dofs`, a full basis
`V` and full displacement snapshots `S` in columns.

```python
from fea_engine import Quad4Marguerre
from rom_engine import EmpiricalCubature

W, K, force, tangent = Quad4Marguerre().cubature_data(coords, D)
Ve = V[dofs]
Kr = np.einsum("eia,eij,ejb->ab", Ve, K, Ve)
model = EmpiricalCubature.fit_batched(
    V, S, dofs.repeat(4, axis=0), force, tangent, weights=W, linear_stiffness=Kr)
fr, Kt = model.reduced_force(q), model.reduced_tangent(q)
```

Each selected point evaluates only membrane terms. The reduced bending and
shear stiffness contributes exactly once. Run `rom_engine/examples/cubature_panel.py`
to compare held-out forces and online cost against full integration and ECSW.
For tall low-rank training matrices, set `block_size` to the number of rows per SVD block. Each block is combined with the previous singular values and right singular vectors before truncation to `n_modes`. The original training matrix still needs to fit in memory.

<a id="s-24b"></a>

## 🧩 ROM: system-driven bases and quadratic manifolds

A thin structure bends easily and stretches stiffly. When it deflects by a few thicknesses, the bending motion pulls the membrane (in-plane) coordinates along, and a basis of vibration modes alone has no in-plane freedom to follow. The modules below add that freedom. They need only plain arrays and callables, never an `fea_engine` object: `K0` and `M` (free-DOF stiffness and mass), `Phi` (M-orthonormal vibration modes), the full-order callables `f_int(u)` and `tangent_fn(u)`, and, for dual modes, a nonlinear static solver `fom_solver(load)`.

**Modal derivatives (`modal_derivatives.py`).** The static derivative `theta_ij` solves `K theta_ij = -(dK/dq_j) phi_i`: how mode `i` changes when mode `j` is excited. `K` is factorised once and `dK/dq_j` comes from two tangent evaluations per mode.

```python
from rom_engine import (static_modal_derivatives, augment_with_derivatives, manifold_from_derivatives,
                        QuadraticManifoldROM, dual_modes, SlowFastROM)

md = static_modal_derivatives(K0, Phi, tangent_fn=tangent_fn, length_scale=L)   # L: a typical length of the model
V, info = augment_with_derivatives(Phi, md, M=M)       # modes + M-orthonormalised derivative vectors
# restrict to the pairs a load actually excites (maximum modal interaction):
#   W = modal_interaction_weights(q_history, dt); pairs = select_modal_derivatives(W, n_select=4)
#   V, info = augment_with_derivatives(Phi, md, pairs=pairs, M=M)
```

**Dual modes (`dual_modes.py`)** need no stiffness derivatives, only a few nonlinear static solves of the full model at response amplitudes that run from linear to strongly nonlinear:

```python
D, dinfo = dual_modes(K0, M, Phi, fom_solver, amplitudes=[0.5 * h, 3 * h, 6 * h], dominant=0)
print(dinfo["n_solves"])        # modes x amplitudes full-order solves
```

The ranking of the candidate dual modes is reconstructed from a partly garbled source equation and is flagged as such in the docstring; treat it as a way to build a basis to compare, not a certified selection.

**Quadratic manifold (`quadratic_manifold.py`).** Instead of adding columns, let the state curve away from the mode subspace, `u = Phi q + 1/2 Omega(q, q)`, keeping the same number of coordinates. `manifold_from_derivatives` sets `Omega` to the modal derivatives; `fit_quadratic_manifold(Phi, snapshots, M=M)` fits it from snapshots instead. The reduced mass `P^T M P` and a convective force then depend on `q`, and `QuadraticManifoldROM` handles that:

```python
man = manifold_from_derivatives(Phi, md, M)
rom = QuadraticManifoldROM(man, f_int=f_int)
q = rom.static_solve(F)         # solves P(q)^T (f_int(Gamma(q)) - F) = 0
u = man.map(q)
# t, Q, Qd = rom.simulate(load_fn, q0, qd0, dt, n_steps)     # explicit RK4, for small problems
```

For hyper-reduction, `ManifoldECSW.fit(man, Q, elem_dofs, elem_force_fn)` selects weighted elements from the tangent-space-projected element forces. `Q, _ = lifted_training_states(man, amplitudes)` generates the training coordinates by lifting modal coordinates inside a box, so no full-order simulation is run.

**Slow-fast condensation (`slow_fast.py`).** Keep the bending modes as slow coordinates and treat the derivative vectors as quasi-static fast coordinates solved out by an inner Newton iteration:

```python
sf = SlowFastROM(Phi, V[:, Phi.shape[1]:], f_int, tangent_fn)
q = sf.static_solve(F)
u = sf.state(q, F)
```

It reproduces the coupled Galerkin solve on the same basis; what it changes is the structure of the problem, not the answer. The fast coordinates' inertia is dropped, which is valid when the membrane frequencies are far above the bending ones.

**Also in this family.** `nnm_backbone_in_subspace` (backbone of an augmented-subspace model, identified from tangent probes by `enhanced_enforced_displacement_rom`), `free_interface_cms` and `reduce_interface` (Rubin and MacNeal free-interface reduction, interface reduction by characteristic constraint modes; `K` must be non-singular), `mode_sensitivities` (how modes move with a parameter such as an imperfection amplitude) and `compare_bases` / `effective_speedup` / `break_even_queries` (compare several bases on the same inputs and charge offline cost against online queries).

**What it did on the test beam.** A 20-element clamped-clamped geometrically nonlinear beam, loaded along mode 1 to three thicknesses of mid-deflection, relative error against the full nonlinear static solve:

| Reduced model | Coordinates | Error |
|---|---:|---:|
| 3 vibration modes | 3 | 6.8% |
| + 6 modal-derivative vectors | 9 | 0.57% |
| + 3 dual modes (3 amplitudes, 9 full-order solves) | 6 | 1.3% |
| Quadratic manifold from the derivatives | 3 | 0.57% |
| Slow-fast, same bending and derivative vectors | 3 slow | 0.57% |

**Speed.** The table above says nothing about time, and a smaller basis is not automatically faster: Galerkin on any basis still calls the full-order internal force at every Newton iteration. `examples/system_driven_bases_timing.py` times a sweep of 8 load levels (1 to 4 thicknesses) against the full-order Newton solver on three mesh sizes. Measured here (2 CPU cores, NumPy, best of 3; worst relative error over the sweep; your machine will differ):

| Mesh (free DOFs) | Full-order, per query | Reduced model | Error | Per-query speed-up | Offline | Break-even queries |
|---|---:|---|---:|---:|---:|---:|
| 20 elements (57) | 34 ms | Galerkin, 3 modes | 7.8% | 3.2x | 0 | 0 |
| | | Galerkin, modal-derivative basis | 0.81% | 3.2x | 0.01 s | 1 |
| | | polynomial force (EED) | 0.97% | 4.3x | 1.6 s | 63 |
| | | quadratic manifold + ECSW (14 of 20 elements) | 0.81% | 3.0x | 0.04 s | 2 |
| 100 elements (297) | 200 ms | Galerkin, 3 modes | 8.4% | 3.3x | 0 | 0 |
| | | Galerkin, modal-derivative basis | 0.83% | 2.9x | 0.06 s | 1 |
| | | polynomial force (EED) | Newton did not converge | n/a | n/a | n/a |
| | | quadratic manifold + ECSW (16 of 100) | 0.83% | 10.9x | 0.24 s | 2 |
| 400 elements (1197) | 1.82 s | Galerkin, 3 modes | 15% | 5.4x | 0 | 0 |
| | | Galerkin, modal-derivative basis | 3.7% | 5.2x | 0.43 s | 1 |
| | | polynomial force (EED) | 13.7% | 168x | 18.7 s | 11 |
| | | quadratic manifold + ECSW (23 of 400) | 4.1% | 57x | 1.06 s | 1 |

What this shows: the speed comes from not evaluating the full-order force, not from the basis itself. On the small mesh nothing gains more than about 4x. The manifold with ECSW pays off as the mesh grows (3x, 11x, 57x) and breaks even after one or two queries; over the 8-query sweep at 400 elements its effective speed-up, with the 1 s offline cost charged, is 11x. The polynomial (EED) force is the fastest per query at 400 elements (168x), but its offline cost is the highest (the tangent probes assemble the full tangent 361 times) and it was less accurate than Galerkin on the same basis (13.7% against 3.7%), and its Newton solve failed to converge on the 100-element mesh, so treat it as the least robust of the four. Accuracy of every reduced model got worse on the finer meshes with the same modes. One beam, one load direction.

**Transient and shell runs.** The same script (`python examples/system_driven_bases_timing.py <beam|shell> <size> <n_sweep>`) also releases the structure from its static state at about 2.2 to 2.8 thicknesses for two linear periods and compares against full-order average-acceleration Newmark (the manifold uses RK4). Shells are a clamped square corotational MITC plate under uniform pressure (a coarse mesh: its first frequency is about 20% above the analytic value). Same machine; error is the worst relative field error over time.

| Case | Full-order | Reduced model | Error | Speed-up | Offline | Break-even |
|---|---:|---|---:|---:|---:|---:|
| Beam, 100 el., transient (200 steps) | 6.6 s | Galerkin, 3 modes | 67% | 1.2x | 0 | 0 |
| | | Galerkin, modal derivatives | 1.6% | 1.0x | 0.06 s | never |
| | | polynomial force (EED) | Newton did not converge | n/a | n/a | n/a |
| | | quadratic manifold + ECSW (16 of 100) | 2.2% | 9.0x | 0.24 s | 1 |
| Plate 4x4 (54 DOFs), static, 5 loads | 5.4 s/query | Galerkin, 3 modes | 0.37% | 3.1x | 0 | 0 |
| | | Galerkin, modal derivatives | 0.04% | 3.0x | 2.0 s | 1 |
| | | polynomial force (EED) | 0.04% | 369x | 124 s | 24 |
| | | quadratic manifold + ECSW (16 of 16) | 0.04% | 3.7x | 4.5 s | 2 |
| Plate 4x4, transient (100 steps) | 86 s | Galerkin, 3 modes | 2.3% | 1.0x | 0 | 0 |
| | | Galerkin, modal derivatives | 0.09% | 1.0x | 2.0 s | 5 |
| | | polynomial force (EED) | 0.09% | 114x | 124 s | 2 |
| | | quadratic manifold + ECSW | 2.1% | 4.0x | 4.5 s | 1 |
| Plate 6x6 (150 DOFs), static, 5 loads | 13.2 s/query | Galerkin, 3 modes | 7.6% | 4.0x | 0 | 0 |
| | | Galerkin, modal derivatives | 7.7% | 3.8x | 4.4 s | 1 |
| | | polynomial force (EED) | 7.7% | 1473x | 274 s | 21 |
| | | quadratic manifold + ECSW (19 of 36) | 7.7% | 6.7x | 9.7 s | 1 |
| Plate 6x6, transient (100 steps) | 283 s | Galerkin, 3 modes | 8.5% | 1.6x | 0 | 0 |
| | | Galerkin, modal derivatives | 7.5% | 1.6x | 4.4 s | 1 |
| | | polynomial force (EED) | 7.5% | 406x | 274 s | 1 |
| | | quadratic manifold + ECSW | 7.5% | 10.0x | 9.7 s | 1 |

What this shows: in transient runs Galerkin on any basis is about 1x to 1.6x, because the full-order force is evaluated at every Newton iteration of every step. The manifold with ECSW gives 9x on the 100-element beam and 4x to 10x on the plates, and its offline cost is repaid in one run. The polynomial force is two to three orders of magnitude faster per run, but its tangent probes cost 124 s and 274 s on the plates and it failed on the beam transient, so it only pays off when the same model is run many times. On the 4x4 plate the nonlinearity is mild: ECSW kept all 16 elements, and the manifold's 2.1% transient error is a period error (0.16%) and is no better than three modes alone. On the 6x6 plate every reduced model, including the 9-vector bases, sits at 7.5% to 7.7% in both static and transient runs; we did not find out why, so treat the 6x6 accuracy numbers as unexplained (the speed-ups are unaffected). Beam at 400 elements was not run for the transient case. One plate geometry and one load shape.

The free-vibration backbone in the derivative-augmented subspace agreed with a full-order Newmark run to within 3% at the two amplitudes tested.

> [!NOTE]
> Each function has an opt-in PyTorch counterpart named `torch_*` in `rom_engine/torch_system_bases.py` (import the module directly; it is not re-exported). The full-order callables must then be torch-native. For the small dense matrices of a reduced model the NumPy path is often faster; the torch versions are for batched or differentiable use.

<a id="s-25"></a>

## 🧭 Choosing a ROM method

| You have... | Reach for... |
|---|---|
| One fixed linear FE model, want a fast reduced solve | `PodBasis` + `GalerkinROM` |
| A linear model that varies with a parameter, want a fast sweep | + `AffineDecomposition` |
| A linear model, want fast harmonic/frequency sweeps | `FrequencyROM` (+ `greedy_train_frequency_basis`, `SingularValueLowerBound` if you need adaptive training or a certified bound) |
| A linear model with a truncated modal basis, want the static response fixed cheaply | `mode_acceleration_correction`/`mode_acceleration_response`, or `augmented_basis` |
| A linear model with explicit inputs/outputs, want a small transfer-function ROM local to one frequency | `KrylovROM` (`two_sided=True` for roughly double the matched moments) |
| A linear model with explicit inputs/outputs, want accuracy across the WHOLE frequency range with a certified bound | `BalancedTruncationROM` |
| Only measured/sampled frequency-response DATA, no matrices | `LoewnerROM` (+ `screen_physical_modes`) |
| A geometrically nonlinear model, want a fast reduced solve or time integration | `MultiFidelitySurrogate`/`PolynomialModalROM` (or `NeuralSurrogate` for a larger training set) + `integrate_newmark_surrogate` |
| A nonlinear model's backbone curve (amplitude-dependent frequency) | `HarmonicBalanceSystem` + `solve_nnm_backbone` |
| A geometrically nonlinear thin structure whose mode basis misses the in-plane (membrane) response | `static_modal_derivatives` + `augment_with_derivatives`, or `dual_modes` when you only have a nonlinear static solver, or `QuadraticManifoldROM` to keep the coordinate count (see the system-driven bases section above) |
| A unilateral contact problem, repeated for varying loads or obstacles | `ContactROM` with a POD displacement basis and `nonneg_dual_basis`; `greedy_contact_sampling` + `ContactConditionIndicator` to choose snapshots |
| A transient with contact | `ContactROM.solve_dynamic` (reduced BDF2), full-order reference `solve_contact_dynamics(..., scheme="bdf2")` |

---

<a id="s-26"></a>

# 🖼️ Example Gallery

Runnable, end-to-end scripts, grouped by workflow.

For a guided, numbered tour instead of this topic-by-topic list, see the
dedicated galleries: `fea_engine/examples/gallery/` (`fea_01_...` through
`fea_18_...`, plus the related `fea_scipy_vs_torch_gpu_benchmark.py`
solver-backend benchmark one level up) and `rom_engine/examples/gallery/`
(`rom_01_...` through `rom_08_...`) — each script is self-contained,
prints its own validation numbers, and saves a plot; see each folder's
own `fea_README.md`/`rom_README.md` for the full script-by-script
breakdown.

Contact examples: `fea_03_hertzian_contact.py` (penalty contact, qualitative pressure shape), `fea_17_hertz_line_contact.py` (exact Signorini vs Johnson cylinder and wedge: half-width 5%, peak pressure 1.5% on the gallery mesh), `fea_09_sparse_obstacle_contact.py` (`Quad4Laplace` membrane, `solve_contact_static_sparse`, route timing), `fea_10_bdf2_contact_dynamics.py` (BDF2 against the default scheme, bar impact) and `rom_07_contact_rom_dynamics.py` (dynamic contact ROM, greedy against random snapshots).

```python
from fea_engine import indent_hertz_cylinder, e_star, hertz_line_half_width, hertz_line_peak

res = indent_hertz_cylinder(R=10.0, delta=0.04, E=2.1e5, nu=0.3)
a = hertz_line_half_width(res.P, 10.0, e_star(2.1e5, 0.3))
p0 = hertz_line_peak(res.P, a)
```

<a id="s-27"></a>

## 🏗️ Structural mechanics

- **Cantilever statics/modal/transient** — `fea_engine/examples/main.py`
  runs 8 problems end to end against closed-form references; the
  Quickstart section above walks through the static case by hand.
- **Buckling** — linear buckling eigenproblem examples.
- **Arc-length snap-through** — through-a-limit-point nonlinear statics.
- **Plasticity and hyperelasticity** — path-dependent and large-strain
  material examples.
- **Delamination against experiments** — `fea_engine/examples/delamination_validation/`
  compares DCB, ENF and MMB predictions with two published data sets.
- **Shells and 3-D frames** — `Shell4MITC` and `Beam3DEulerBernoulli`
  worked models.
- **Sparse vs. dense timing, higher-order elements** — direct
  performance comparisons.
- **3-D visualization (PyVista)** — `examples/gallery/fea_07_pyvista_visualization.py` (von Mises contour on the
  deformed mesh, deformed 3-D cantilever, `.vtu` export), `fea_08_pyvista_animation_sections_rom.py` (transient and
  mode-shape GIFs, slices and thresholds of a 3-D result, full-order vs POD-reconstructed comparison with error
  metrics) and `fea_16_pyvista_model.py` (beam deformed shape, supports and loads, line probe, iso-surfaces).
  They need `pip install -e ".[viz]"`; see "3-D visualization with PyVista" in the Results section.

See `fea_engine/examples/` for the full, runnable set.

<a id="s-28"></a>

## 📉 Reduced-order modeling

- **`two_region_beam_rom.py`** — the affine-decomposition parametric
  sweep from "ROM: linear workflow" above; run it yourself for the full
  sweep timing. Milliseconds depend on the machine; the held-out error is the accuracy check.
- **`frequency_sweep_cantilever.py`** — `FrequencyROM` against
  `fea_engine`'s own harmonic solver.
- **`greedy_frequency_training.py`** — adaptive basis training in
  action.
- **`certified_bound_cantilever.py`** — the Successive Constraint Method
  bound from "ROM: frequency-domain and certified bounds."
- **`plate_modal_identification.py`** and
  **`mode_shape_vibration_recovery.py`** — `LoewnerROM` against both a
  synthetic fixture and an 867-DOF plate benchmark.

The classical-MOR methods (mode acceleration, `KrylovROM`,
`BalancedTruncationROM`) don't yet have a dedicated example script — see
`rom_engine/tests/test_mode_correction.py`/`test_krylov.py`/
`test_balanced_truncation.py` for further worked patterns.

---

<a id="s-29"></a>

# 🔬 Advanced capabilities (research-grade)

Everything above is deliberately the "everyday" path — the capability
set you'd reach for building and analyzing an ordinary structural model.
Two further layers sit on top: differentiable-simulation/data-
calibration infrastructure, and a set of TensorMesh-inspired
performance/architecture upgrades. Both are additive and opt-in —
nothing above changes any default behavior — and both are narrower/more
specialized, so this section is intentionally a map, not a tutorial:
read the module docstrings and `fea_engine/docs/
consolidated_future_roadmap.md` for the full derivations and validation
detail before building on any of them.

<a id="s-30"></a>

## 🎛️ Differentiable correction / data calibration

The idea of wrapping a whole nonlinear solve as a differentiable layer
so a trainable additive correction term can be calibrated end-to-end
against reference data, via either an adjoint (implicit-differentiation)
backward pass or explicit residual minimization.

- **`fea_engine/differentiable.py`** — the full-order version.
  `AdditiveCorrection` is the protocol a correction term implements
  (`value()`/`jacobian()`, plus `torch_value()`/`parameters()` if
  trainable); `corrected_residual()`/`corrected_tangent()` insert it
  into `R(u) = F_ext - F_int(u) - f_θ(u)`;
  `solve_nonlinear_static_corrected()` is the driver.
  `adjoint_gradient()` differentiates *through* that solve without
  unrolling the Newton iteration. `ScalarFieldCorrection`/
  `MLPCorrection` are the two concrete trainable corrections
  (torch-gated); `calibrate_correction_explicit()` is the training loop.
- **`rom_engine/differentiable_correction.py`** — the reduced-order
  analogue, independently reimplemented at reduced-coordinate scale
  (deliberately *not* importing `fea_engine.differentiable` — see
  `fea_engine_rom_engine_coupling.html`'s shared-pattern-coupling
  section for why): `reduced_residual()`, `ScalarModalCorrection`,
  `calibrate_reduced_correction_explicit()`.
- **`rom_engine/dataset_diagnostics.py`** / **`ensemble_uq.py`** —
  PCA/Sobol-based dataset completeness diagnostics, and the ensemble
  epistemic-UQ wrapper mentioned in "ROM: nonlinear structural ROMs"
  above.

Validation: 8 core tests in `fea_engine/tests/test_differentiable.py`
run and pass unconditionally, no torch needed (the adjoint-formula and
Newton-convergence math is checkable against a hand-coded pure-NumPy
correction). The torch-gated pieces — concrete NN corrections, the
training loops, the topology-optimization adjoint-sensitivity path below
— passed with PyTorch installed: 23/23 in `fea_engine` and 11/11 in `rom_engine`.

<a id="s-31"></a>

## 🏛️ Architecture upgrades (batched assembly, GPU dispatch, topology optimization)

Six additive `fea_engine` modules, each independently opt-in. Nonlinear total-Lagrangian assembly is described in [Batched nonlinear element kernels](#s-17b). The modules below cover linear assembly, solver dispatch, multi-right-hand-side solves, topology optimization and mixed elements.

| Module | What it adds |
|---|---|
| `mesh_transform.py` | `MeshTransformation` — precomputes shape functions/gradients/Jacobians for a whole homogeneous-element-type mesh in one batched NumPy pass, the shared input every other item below builds on. |
| `vectorized_assembly.py` | `assemble_stiffness_vectorized()` / `FESystem.assemble_stiffness(vectorized=True)` — a loop-free global assembly path (one `einsum` + one vectorized sparse scatter) as an opt-in alternative to the existing per-element Python loop. |
| `backend_dispatch.py` | `FESystem(backend="auto")` + `solve_static(verbose=True)` — inspects the assembled system (size, symmetry, SPD-ness) and picks scipy vs. torch automatically, printing a one-line diagnostic; never routes a non-SPD/non-symmetric system to torch regardless of size. |
| `batched_solve.py` | `solve_batched()` / `solve_static_batched()` — one factorization, many right-hand sides (a parametric load sweep) instead of re-solving from scratch each time. |
| `topopt.py` | `topology_optimize_compliance()` — SIMP-based compliance topology optimization (optimality-criteria update + sensitivity filter), reusing the differentiable-correction layer's adjoint machinery for the compliance sensitivity. |
| `mixed_assembly.py` | `assemble_mixed_tet10_p1()` — Taylor-Hood (P2 displacement / P1 pressure) mixed u-p assembly for 3-D solids, an LBB-stable alternative to B-bar for the near-incompressible limit; scoped to the 3-D solid case only (no shell analogue yet). |

None of these six modules are imported into `fea_engine/__init__.py`
(the same "flat, directly-imported-by-the-caller" convention as
`differentiable.py`/`autograd_tangent.py`) — import them explicitly from
their own module path, as shown above. All 47 unconditional tests across the six test files pass. The torch-gated test (`topopt.py`'s adjoint-sensitivity cross-check) needs PyTorch.

`mesh_transform.py`/`vectorized_assembly.py` additionally take
`backend="numpy"` (default) / `backend="torch"` + `device=` — `MeshTransformation(..., backend="torch")`
keeps its shape functions/Jacobians as LIVE `torch.Tensor`s rather than
converting back to NumPy, so `assemble_stiffness_vectorized(...,
backend="torch")` consumes them directly with no GPU→NumPy→GPU round
trip; the one unavoidable host copy happens at the final sparse-scatter
step, since `FESystem.K`'s own contract is always plain NumPy/SciPy
regardless of assembly backend. With PyTorch installed, 11/11 tests for each item agreed with the NumPy path to `atol=1e-3` (float64 summation-order noise at the ~1e11 stiffness scale, the same tolerance the NumPy loop regression uses).

---

<a id="s-32"></a>

# 📘 API Reference

The full per-function reference is the page [API_REFERENCE.html](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html), which lists every public name with its signature. Each script and API name on that page opens the source on GitHub. Each package's own `README.md` covers the same modules.
`CHANGELOG.md` records what changed in each release.

<a id="s-33"></a>

## `fea_engine`

| Module | Role |
|---|---|
| `material.py` | `Material`, `Section`, `D_xxx(mat)` constitutive matrices |
| `mesh.py` | `Mesh`, `MultiBlockMesh`, structured mesh generators, quality checks, plotting |
| `geometry.py` | Dimension-driven `build_system()` shortcut |
| `elements/` | Every registered `Element` subclass; see "Elements and quadrature" above |
| `solver.py` | `FESystem` — assembly, boundary conditions, `solve_static`/`solve_modal`/`solve_frequency_sweep`/`solve_random_vibration`, plus `stress`/`strain`/`von_mises`/`reactions`, `form_linear_system`, `add_spring`/`add_elastic_foundation`/`add_constraint`/`tie` |
| `fields.py`, `series.py` | `FEField` (named, unit-aware solution arrays with `.plot`) and `FieldSeries` (load paths, time histories, modes) |
| `recovery.py` | Stress, strain, von Mises and reactions as `FEField`s |
| `boundary.py` | Springs, Winkler/Robin foundations, linear constraints and ties (`facets_on` lists boundary facets) |
| `coefficients.py` | `by_position`, `by_element`, `from_material`: material, density and thickness that vary in space |
| `linear_system.py` | `ReducedSystem` — the constrained `K`, `F` with `recover` / `reduce_matrix` |
| `export.py` | `write_vtu`, `write_series` — ParaView output |
| `newton_options.py`, `batch.py`, `units.py` | `NewtonOptions`, `batch.map`, unit labels (`SI`, `MM_N_TONNE`) |
| `convergence.py` | `run_study`, `observed_order`, `richardson` for mesh-convergence studies |
| `nonlinear_solver.py` | The four nonlinear drivers, plus `solve_transient_explicit_nonlinear` |
| `loads.py` | `LoadPattern`, `TimeHistoryLoad`, `HarmonicLoad`, `PSDLoad` |
| `damping.py` | `RayleighDamping` and calibration helpers |
| `iterative_solvers.py` | `preconditioned_cg`, `jacobi_preconditioner`, `ssor_preconditioner`, `incomplete_cholesky0`, `multigrid_solve` |
| `adaptivity.py` | `adaptive_refine_solve` and its estimator/marking strategies |
| `mesh_optimization.py` | `optimize_mesh` with quality and ZZ1 criteria (Tri3, Rivara) |
| `contact_hertz.py` | Johnson cylinder/wedge closed forms and exact Signorini indent (`fea_17`) |
| `torch_sparse_solver.py`, `autograd_tangent.py` | The `backend="torch"`/`method="autograd"` dispatch points |
| `differentiable.py` | The full-order differentiable-correction layer (see "Advanced capabilities") |
| `mesh_transform.py`, `vectorized_assembly.py`, `backend_dispatch.py`, `batched_solve.py`, `topopt.py`, `mixed_assembly.py` | The architecture-upgrade modules (see "Advanced capabilities") |

<a id="s-34"></a>

## `rom_engine`

| Module | Role |
|---|---|
| `pod.py` | `PodBasis` — Proper Orthogonal Decomposition, standard and mass-weighted |
| `galerkin.py` | `GalerkinROM` — intrusive projection of `K`/`M`/`F` onto a reduced basis |
| `affine.py` | `AffineDecomposition` — offline/online split for parameter-dependent systems |
| `frequency.py` | `FrequencyROM`, `build_pod_basis_from_frf_snapshots` |
| `greedy.py` | `greedy_train_frequency_basis` — adaptive basis training |
| `scm.py` | `SingularValueLowerBound`, `certified_error_bound` |
| `mode_correction.py` | `mode_acceleration_correction`, `mode_acceleration_response`, `augmented_basis` |
| `krylov.py` | `KrylovROM` — one- and two-sided moment matching |
| `balanced_truncation.py` | `BalancedTruncationROM`, `SingularPerturbationROM`, `FrequencyWeightedBalancedTruncationROM` — all three take `backend="numpy"`/`"torch"` (see `torch_linalg.py`) |
| `hankel_norm.py` | `OptimalHankelNormROM` — same `backend=`/`device=` on its balancing step and its own empirical self-check |
| `torch_linalg.py` | Shared torch-native dense linalg primitives (`torch_solve_continuous_lyapunov`, `torch_solve_sylvester`, `torch_gramian_square_root`) `balanced_truncation.py`/`hankel_norm.py` dispatch to on `backend="torch"` |
| `loewner.py` | `LoewnerROM`, `screen_physical_modes` |
| `nonlinear_rom.py` | `MultiFidelitySurrogate`, `PolynomialModalROM`, `NeuralSurrogate`, `AppliedLoadStrategy` and other training strategies |
| `nonlinear_dynamics.py` | `integrate_newmark_surrogate` |
| `nnm.py` | `HarmonicBalanceSystem`, `solve_nnm_backbone` |
| `differentiable_correction.py` | The reduced-order differentiable-correction layer (see "Advanced capabilities") |
| `dataset_diagnostics.py`, `ensemble_uq.py` | Dataset completeness diagnostics; ensemble epistemic UQ |
| `neural_operator.py`, `reduced_basis_operator.py`, `parameterized_latent_ode.py` | The neural-operator-informed reduced-dynamics routes mentioned at the end of "ROM: nonlinear structural ROMs" — see `fea_engine_rom_engine_coupling.html` for the full explanation |

The tables above are a short pointer list. The page [API_REFERENCE.html](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html) lists all 169 modules.

---

<a id="s-35"></a>

# ⚡ Multi-core, CPU and GPU (PyTorch) usage

Where the time goes decides what to tune. Read this section before you
reach for a GPU: for the model sizes in most examples above, **more CPU
threads or a better solver choice help more than a GPU does**.

<a id="s-36"></a>

## 1. What actually runs in parallel

| Part of the workflow | Parallel by default? | How to control it |
|---|---|---|
| Dense linear algebra (`numpy`/`scipy` LAPACK/BLAS: dense `solve`, `eigh`, SVD for POD, matrix products, Gramians) | Yes, multi-threaded BLAS | Thread environment variables (Section 2) |
| SciPy sparse direct solve (`splu`/`spsolve`) and sparse matrix-vector products | No, single-threaded | Use a dense path, `backend="torch"`, or run independent cases in separate processes |
| Element assembly (Python loops, or the vectorized batch path) | No, single-threaded Python/NumPy | Vectorized assembly (see "Architecture upgrades"); multiple processes for independent models |
| `rom_engine` frequency/amplitude sweeps (`frequency_sweep`, `amplitude_sweep` in `rom_engine.attractor`) | Optional | `n_jobs=N` (process pool). The model and arguments must be picklable, so use module-level functions, not lambdas or local closures. `n_jobs=1` (default) runs serially |
| PyTorch (`backend="torch"`) CPU kernels | Yes, intra-op threads | `torch.set_num_threads(N)` (Section 3) |
| PyTorch on GPU (`device="cuda"`) | Massively parallel on the GPU | Section 4 |

These mechanisms are not interchangeable, and their speed-ups do not add. BLAS threads parallelise dense numerical kernels. `n_jobs` and separate processes run independent cases. Vectorised assembly removes Python-loop overhead and stays on the CPU. A sparse iterative solve changes the algorithm. `backend="torch"` changes the library, and `device="cuda"` runs only the operations listed in the solver capability table. `n_jobs`, `backend="torch"` and `sparse=True` are separate choices.

<a id="s-37"></a>

## 2. Setting the number of CPU threads (NumPy / SciPy)

BLAS reads its thread count **when NumPy is first imported**, so set it
before importing `numpy`, `fea_engine` or `rom_engine`. Set all four
variables, because different NumPy builds use different ones (OpenBLAS,
MKL/Anaconda, generic OpenMP):

```powershell
# Windows PowerShell -- current session only
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:NUMEXPR_NUM_THREADS = "4"
python my_script.py
```

```bash
# Linux / macOS
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
python my_script.py
```

Or from inside a script, before the first `import numpy`:

```python
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "4"
import numpy as np            # only now
from fea_engine import FESystem
```

Check what NumPy is actually using (needs `pip install threadpoolctl`):

```python
from threadpoolctl import threadpool_info
print(threadpool_info())      # lists the BLAS library and its num_threads
```

Measured example (2-core machine, one 2500 x 2500 dense matrix product):
`1` thread took `0.66 s`, `2` threads took `0.40 s`. Gains depend on matrix
size and BLAS build; very small systems (a few hundred DOF) get no benefit
and can even slow down from thread start-up cost.

Rules of thumb:

- Set the thread count to the number of **physical** cores, not logical (hyper-threaded) cores.
- If you also run several processes at once (`n_jobs`, several scripts, several Streamlit users), set threads per process so that `processes x threads <= physical cores`. Oversubscription slows everything down.
- On a laptop leave one core free so the machine stays responsive.

<a id="s-38"></a>

## 3. PyTorch on the CPU

```python
import torch
print(torch.get_num_threads())          # intra-op threads used by torch kernels
torch.set_num_threads(4)                # set once at the top of your script

sys = FESystem(mesh, elem, thickness=0.02, backend="torch")      # device="cpu" implicit
U = sys.solve_static()
```

- `backend="torch"` changes which routine runs: dense `torch.linalg.solve` for `sparse=False`, Jacobi-preconditioned sparse CG for `sparse=True` (SPD systems only). This is a different algorithm from the SciPy default, not just a different library, so for small or moderately sized models SciPy's direct solve is often as fast or faster. Measure before switching.
- `backend="auto"` picks for you at solve time: SciPy for small or non-SPD systems, torch CG for SPD systems with more than `5000` free DOF (`AUTO_DOF_THRESHOLD` in `fea_engine.backend_dispatch`). Call `solve_static(verbose=True)` to print which backend was chosen and why.
- Threads used by NumPy (Section 2) and by torch (`torch.set_num_threads`) are separate settings. Set both if you mix the two.
- Default precision of the torch routines is float64, the same as NumPy.

<a id="s-39"></a>

## 4. PyTorch on a GPU

### 4.1 Check the installation first

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())                       # must be True
print(torch.cuda.get_device_name(0))                   # e.g. your GPU model
print(torch.cuda.get_device_capability(0))             # compute capability, e.g. (8, 6)
print(torch.version.cuda)                              # CUDA version this torch build uses
```

If `is_available()` is `False`: you installed the CPU wheel (use the
`cuXXX` wheel from Installation), your NVIDIA driver is too old for that
CUDA build, or the machine has no NVIDIA GPU. AMD and Intel GPUs need a
different PyTorch build and are not covered or tested here. The
dashboard's *Environment* page shows the same torch/CUDA status.

### 4.2 Switching a solve to the GPU

Only `device=` changes; mesh, element, material, loads and BCs stay as they are:

```python
sys = FESystem(mesh, elem, thickness=0.02, backend="torch", device="cuda")
U = sys.solve_static()

# nonlinear transient / displacement control: GPU linear solve inside each Newton step
solve_nonlinear_transient(sys, mat, load, T_total, dt, backend="torch", device="cuda")

# many load cases against one stiffness matrix (one factorisation, many right-hand sides)
from fea_engine.batched_solve import solve_batched
X = solve_batched(K, B, backend="torch", device="cuda")

# ROM: balanced truncation / Hankel singular values on the GPU
from rom_engine.balanced_truncation import hankel_singular_values
hsv = hankel_singular_values(A, B, C, backend="torch", device="cuda")
```

Coverage is selective. The capability table in Solvers is the list to use. A nonlinear transient call with `backend="torch", device="cuda"` moves the Newton linear solve to the GPU. Residual and tangent assembly stay in NumPy. `solve_modal`, `solve_linear_buckling` and the explicit transient drivers remain SciPy/NumPy-only.

### 4.3 When a GPU helps, and when it does not

| Situation | Expect |
|---|---|
| Small model (a few thousand DOF or less) | **Slower** on GPU: data transfer and kernel launch overhead dominate. Stay on the CPU |
| Large sparse SPD system (tens of thousands of DOF and up), iterative CG | Can be faster on GPU; this is the intended use |
| Many repeated solves with the data already on the device (Newton loops, parameter sweeps) | Transfer cost is amortised, so gains are more likely |
| Ill-conditioned systems, iterative solve without a good preconditioner | CG needs many iterations; a direct CPU solve may win |
| Consumer GeForce card in float64 (the default precision) | float64 throughput is a small fraction of float32 on these cards, so the speed-up can be modest or absent. Data-centre GPUs (A100/H100 class) do not have this penalty |
| float32 on GPU | Faster, but accuracy is limited to about 1e-6 relative; check the residual before trusting the result |

Compare the same model with `backend="scipy"` and with `backend="torch", device="cuda"`, including the results and the wall time, and keep the faster one. A benchmark script is in
`fea_engine/examples/fea_scipy_vs_torch_gpu_benchmark.py`.

When timing a GPU run, call `torch.cuda.synchronize()` before reading the
clock, because CUDA kernels run asynchronously:

```python
import time, torch
if torch.cuda.is_available():
    torch.cuda.synchronize()
t0 = time.perf_counter()
U = sys.solve_static()
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(time.perf_counter() - t0, "s")
```

### 4.4 Memory

A dense `n x n` float64 matrix needs `8 n^2` bytes, so 20,000 DOF is
about 3.2 GB for the matrix alone, and a dense solve needs a second
copy. Use `sparse=True` (CG path) for large models. If you see
`CUDA out of memory`, reduce the model, switch to the sparse path, or
use float32. `torch.cuda.memory_allocated()` shows current use.

### 4.5 Choosing the GPU, and several GPUs

```powershell
$env:CUDA_VISIBLE_DEVICES = "1"        # use only the second GPU; it then appears as cuda:0
```

`device="cuda:1"` also works where a function accepts a torch device
string. The packages do not split one solve across several GPUs; use
several GPUs by running independent cases in separate processes, each
with its own `CUDA_VISIBLE_DEVICES`.

### 4.6 Known problems

- **`OMP: Error #15` on Windows with Anaconda:** NumPy (MKL) and pip-installed PyTorch both load an OpenMP runtime. `$env:KMP_DUPLICATE_LIB_OK = "TRUE"` lets the process continue. It does not repair a numerical result, and a fresh environment is the cleaner fix.
- **Pascal / GTX 10-series GPUs:** PyTorch 2.8+ CUDA builds dropped them; use PyTorch 2.7.x with a matching `cuXXX` wheel (see Installation).
- **`import torch` fails:** the installed wheel cannot load its libraries. A CUDA wheel can import on a machine with no NVIDIA GPU; check `torch.cuda.is_available()` separately. Install the CPU wheel if you do not want a CUDA build.
- **Results differ in the last digits between SciPy and torch:** expected (different summation order and algorithms). The test suite compares with tolerances, for example about `1e-6` relative for the CG paths.

<a id="s-40"></a>

## 5. Running the dashboard with several cores or a GPU

The dashboard reads the core count before NumPy loads:

```powershell
cd fea_rom_dashboard
$env:FEA_ROM_CORES = "4"               # sets the four BLAS thread variables for the dashboard process (a variable you already set yourself is not overwritten)
streamlit run streamlit_app.py
# or, after `pip install -e .`:   fea-rom-dashboard --cores 4
```

- Workflows that need torch are disabled automatically when torch is not importable, and the CUDA option appears only when `torch.cuda.is_available()` is true (see the *Environment* page). The Model builder and Dual-stage pages use NumPy/SciPy only, so they need no GPU.
- The dashboard's snapshot loop is serial; extra cores help through BLAS threads in the dense solves, not through parallel snapshots.
- All users of one Streamlit server share its CPU cores, so set cores per server to match the number of simultaneous users.
- The in-browser real-time ROM viewer runs on the user's own machine and needs no server cores while sliders move.

<a id="s-41"></a>

## 6. Quick decision guide

| You want to... | Do this |
|---|---|
| Speed up dense-matrix-heavy steps (POD, Gramians, modal, dense solves) | Raise BLAS threads (Section 2) |
| Run a frequency/amplitude sweep faster | `n_jobs=N` on `rom_engine.attractor` sweeps; lower BLAS threads per process |
| Run many independent models/cases | Separate processes with `OMP_NUM_THREADS=1` each |
| Solve a large SPD sparse system | Try `backend="auto"`, then `backend="torch", sparse=True`; add `device="cuda"` if a GPU is available |
| Solve a small or moderate model | Stay on the SciPy default |
| Get exact tangents for a nonlinear solve | `method="autograd"` (needs torch; improves accuracy, not speed) |
| Train a differentiable correction | torch required; GPU optional |
| Diagnose slowness | `solve_static(verbose=True)`, `threadpool_info()`, `torch.cuda.is_available()` |
| Solve contact on a large sparse model | `solve_contact_static_sparse` (route `reduced` for `B = I`, `saddle` otherwise; `fallback=True` if a route fails) |
| Time-step an impact with contact | `solve_contact_dynamics(..., scheme="bdf2")`; compare the energy with the default scheme |
| Speed up assembly of a large nonlinear (total-Lagrangian) model | `fes.batched = True` and `sparse_tangent=True` (see "Batched nonlinear element kernels") |

---

<a id="s-42"></a>

# 📈 Performance

These takeaways summarize the benchmark measurements in the linked chapters. Timings are measurements, and they are not performance guarantees. A kernel speed-up is not an end-to-end simulation speed-up. For the reduced-order sweep, the quoted time is the online query loop; building the basis is an offline cost paid before those queries. Capturing the training-snapshot energy does not by itself show the error on an unseen load.

| Takeaway | Where the numbers are |
|---|---|
| A small or moderate model is fine on the SciPy default. Time a large sparse system before changing backend. | [Solvers](#s-15), [Multi-core, CPU and GPU](#s-35) |
| Batched nonlinear assembly helps large total-Lagrangian models. The gain depends on the element, and a kernel speed-up is not an end-to-end simulation speed-up. | [Batched nonlinear element kernels](#s-17b) |
| A reduced sweep is fast only after the offline basis exists. Check the error on a load that was not used to build the basis. Training-snapshot energy is a separate quantity. | [ROM: linear workflow](#s-20) |
| Large frictionless contact belongs on the sparse routes. Check the energy history when the contact scheme is BDF2. | [Unilateral contact](#s-17a) |
| PyTorch changes only the solves listed in the capability table. Other analyses stay on SciPy. | [Solvers](#s-15), [Differentiability and GPU backends](#s-19) |

For raw benchmark scripts and scaling behavior beyond what's captured
here, see `fea_engine/examples/` (sparse-vs-dense timing, higher-order
elements) and each package's own test suite, which is what produced
every number above.

---

<a id="s-43"></a>

# 🧭 Where to go deeper

- `fea_engine/README.md` — the full module reference, every validation,
  every design decision.
- `fea_engine/examples/` — runnable scripts for buckling, arc-length
  snap-through, plasticity, hyperelasticity, shells, 3-D frames,
  sparse-vs-dense timing, higher-order elements.
- `fea_engine/examples/gallery/` — the numbered `fea_01_...`–`fea_18_...`
  gallery (see its own `fea_README.md`) and the sibling
  `fea_scipy_vs_torch_gpu_benchmark.py` solver-backend benchmark.
- `fea_engine/docs/geometry_meshing_alternatives_research.md` — how to
  bring in CAD-authored geometry (CadQuery, FreeCAD, Gmsh's own GUI) and
  quadratic meshing.
- `fea_engine/docs/consolidated_future_roadmap.md` — the full
  development history with full validation detail.
- [API_REFERENCE.html](https://abhi2k16.github.io/fea-rom-computation-suite/API_REFERENCE.html) — every public name with its exact signature and verified examples. Script and API names open the source on GitHub.
- `CHANGELOG.md` — what changed in each release of both packages.
- `rom_engine/README.md` — the full module reference and every
  validation result.
- `rom_engine/examples/` — the six complete, runnable scripts listed in
  the Example Gallery above.
- `rom_engine/examples/gallery/` — the numbered `rom_01_...`–`rom_08_...`
  gallery mirroring `fea_engine`'s (see its own `rom_README.md`).
- `rom_engine/docs/` — the phased design/roadmap documents for
  frequency-domain ROM, greedy training + error bounds, non-intrusive
  identification, the nonlinear-surrogate-ROM family, and classical
  structural-dynamics/systems-and-control MOR
  (`classical_mor_roadmap.md`).
- `fea_engine_rom_engine_coupling.html` (this folder) — a general-
  purpose, term-by-term explanation of how the two packages couple, the
  torch-optional switch pattern, and every ROM formulation route in the
  package, including the newer neural-operator-informed routes not
  covered in day-to-day detail here.
