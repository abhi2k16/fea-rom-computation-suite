# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_engine -- a small, additive from-scratch FEA package.

This is a restructured, pip-installable version of the original
fea_package (16 development modules, all validated). No solver logic
changed during the restructuring -- every class/function was moved
verbatim (byte-for-byte diffed against the original during migration);
only file organization and import paths changed, plus the addition of
proper packaging metadata and a NumPy-style docstring layer for Sphinx.

Modules
-------
material         : materials, section properties, constitutive (D) matrices
damping          : Rayleigh and modal damping models
mesh             : mesh generation (structured/mapped) and boundary-node selection
grading          : geometry-agnostic mesh-grading/sizing-function math shared by
                    mesh.py
build_mesh       : the grading-aware mesh dispatcher (build_mesh()) -- decides
                    whether/how to grade from a feature list and refuses
                    rotational-DOF elements on unverified curved/unstructured
                    topology
geometry         : dimension-driven front end (dim -> mesh -> default element ->
                    FESystem); Gmsh-backed geometry support (arbitrary CAD-like
                    shapes, STEP/IGES/BREP import) has been removed -- see
                    geometry/__init__.py
elements         : Gauss-Legendre integration engine + element formulations,
                    organized by family (base, solids, plates, beams, trusses,
                    contact)
loads            : load definitions (static, time-history, harmonic, PSD)
solver           : global assembly, boundary conditions, static/modal/dynamic
                    solve + generic nonlinear assembly + contact elements
nonlinear_solver : incremental Newton-Raphson drivers (geometric, material,
                    and contact/boundary nonlinearity)
postprocess      : derived response quantities (modal participation, PSD stats)
fields           : FEField -- the ndarray-subclass solution vector returned by the solvers, with
                    named access (U.component("uy", nodes="tip"), U.nodal, U.magnitude())
newton_options   : NewtonOptions -- shared tol/max_iter/line_search settings for the nonlinear drivers
batch            : batch.map(fn, items, n_jobs=...) for parameter sweeps and load cases
series           : FieldSeries -- multi-step results (load path, time history, modes) with one access style
linear_system    : ReducedSystem -- FESystem.form_linear_system(): constrained K, F plus recover()
export           : export.write_vtu / write_series -- ParaView (.vtu, .pvd) output of meshes and results
equation_ordering: order of the equations with the least work for a direct solution (nested dissection, minimum degree, by columns)
iterative_solvers: fill-reducing reordering, preconditioners, conjugate
                    gradients, classical stationary iterations, and geometric
                    multigrid for structured Quad4 grids. Independent of
                    FESystem's own direct-solve path -- opt-in, not a
                    replacement.
fracture         : J-integral (domain form) and interaction-integral K_I / K_II for 2-D linear-elastic Quad4/Tri3
                    solutions with a slit crack; slit_rectangle_mesh() builds the test geometry.
adaptivity       : a posteriori error estimation,
                    marking strategies, conforming (Rivara longest-edge)
                    local refinement, mesh-hierarchy tracking, and the
                    solution-driven adaptive refinement loop. Scoped to
                    Tri3PlaneStress -- see the module's own docstring.
mesh_optimization: quality and ZZ1 (relative energy) criteria plus
                    optimize_mesh(), a criterion-driven Rivara loop on
                    Tri3 meshes (quality-only or after a plane-stress
                    solve). Nested gallery:
                    examples/gallery/mesh_optimization/.
contact_hertz    : Johnson line-contact closed forms and an exact
                    Signorini indent of a plane-strain block
                    (indent_hertz_cylinder, indent_wedge). Gallery
                    fea_17_hertz_line_contact.py.
visualization    : optional 3-D visualization with PyVista
                    (visualization.pyvista_plot, `pip install fea_engine[viz]`):
                    Mesh -> pyvista grid, field contours, deformed shapes,
                    VTK export, animations, slices/clips, full-vs-reduced
                    comparison, load/support glyphs, line probes, iso-surfaces;
                    beams/plates/shells map named translational DOFs.
                    mesh.py's matplotlib plot_mesh_2d/plot_mesh_3d/
                    plot_mesh_annotated stay available. The Gmsh-native
                    renderer (visualization.gmsh_plot) was removed --
                    see visualization/__init__.py

Design principle: every axis of variation (new material law, new
geometry, new element type, new load type, new solution strategy) lives
behind a small registry or a subclass, so extending the package means
ADDING a function/class, not editing existing ones. See each module's
docstring for the specific extension point.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from . import (material, damping, mesh, grading, build_mesh, geometry, elements, loads, solver,
               postprocess, nonlinear_solver, iterative_solvers, adaptivity, mesh_optimization,
               contact_hertz, fracture)

# Flat re-exports: every script in this project imports its handful of
# needed names directly off `fea_engine` (`from fea_engine import
# Material, Quad4PlaneStress, rectangle_mesh, FESystem, ...`) rather
# than off each submodule -- this is that flat namespace.
# Gmsh-backed geometry/visualization support (formerly geometry.gmsh_engine
# and visualization.gmsh_plot) has been removed from this package entirely
# -- see geometry/__init__.py and visualization/__init__.py.
from .material import (Material, Section, Section3D, PlasticMaterial1D, D_plane_stress,
                        D_plane_strain, D_solid3d, D_mindlin_plate, EI_beam,
                        beam3d_rigidities, beam3d_mass_props, CONSTITUTIVE_REGISTRY,
                        PlasticMaterialJ2, NeoHookeanMaterial, j2_radial_return_3d,
                        j2_radial_return_plane_stress,
                        PlasticMaterialJ2Kinematic, j2_radial_return_3d_kinematic,
                        neo_hookean_pk2_stress, D_shell, shell_rho_matrix)
from .damping import RayleighDamping, ModalDamping, FieldDamping
from .mesh import (Mesh, MultiBlockMesh, line_mesh, rectangle_mesh,
                    rectangle_with_hole_mesh_quarter, rectangle_with_hole_mesh_quarter_full,
                    graded_partition, rectangle_mesh_from_partitions, weld_meshes,
                    mirror_mesh, extrude_mesh,
                    hole_in_rectangle_mesh, hole_in_rectangle_mesh_graded,
                    box_mesh, box_with_hole_mesh, plot_mesh_2d, plot_mesh_3d,
                    plot_mesh_annotated)
from .grading import (Hole, Fillet, EdgeBias, Notch, GradingPlan, MeshGradingError,
                       plan as grading_plan, graded_partition as grading_graded_partition,
                       growth_ratio_of_partition, grade_for_growth_ratio, geometric_partition, partition_from_density,
                       threshold_field_size, dist_max_for_growth_ratio,
                       DEFAULT_GROWTH_RATIO)
# NOTE: build_mesh() the function is deliberately NOT flattened to
# `fea_engine.build_mesh` -- that name is already the SUBMODULE (see the
# "Modules" list above), and rebinding it here would shadow one with the
# other depending on import order. Call it as `fea_engine.build_mesh.
# build_mesh(...)` or `from fea_engine.build_mesh import build_mesh`.
from .build_mesh import RectangleWithHole, ROTATIONAL_DOF_ELEMENTS
from .elements import (Element, gauss_product, Quad4PlaneStress, Hex8Solid3D,
                        Quad4MindlinPlate, Quad4Laplace, Beam2DEulerBernoulli, TrussTL2D,
                        TrussPlastic2D, Beam2DCorotational, Beam2DReissner, GapContactPenalty,
                        Tri3PlaneStress, Tet4Solid3D, GapContactCurvedFriction,
                        Quad8PlaneStress, Hex20Solid3D, Tet10Solid3D,
                        Beam3DEulerBernoulli, Beam3DCorotational, Hex8PlasticJ2, Tet4NeoHookean,
                        Tet10SolidTL, Shell4MITC, Shell4MITCCorotational, Shell4Director,
                        Quad4Marguerre,
                        Tri6PlaneStress, Hex8SolidBbar, Quad4PlasticJ2PlaneStress,
                        Hex8PlasticJ2Kinematic,
                        NodeToSegmentContact2D, NodeToSegmentContact2DFriction,
                        NodeToSurfaceContact3D, closest_point_on_triangle_3d, find_contact_pairs_3d,
                        closest_point_on_segment_2d, find_contact_pairs_2d,
                        ELEMENT_REGISTRY)
from .solver import FESystem
from .fields import FEField
from .series import FieldSeries
from .newton_options import NewtonOptions
from . import batch, units, export, coefficients, recovery, boundary, convergence
from .linear_system import ReducedSystem
from .iterative_solvers import (
    reverse_cuthill_mckee, fill_in_count, permuted_solve,
    jacobi_preconditioner, ssor_preconditioner, incomplete_cholesky0,
    preconditioned_cg, jacobi_solve, gauss_seidel_solve, sor_solve,
    structured_quad_hierarchy, node_prolongation_matrix, dof_prolongation_matrix,
    restrict_prolongation_to_free_dofs, galerkin_coarse_operator,
    v_cycle, multigrid_solve, grid_prolongation, MultigridPreconditioner,
)
from .equation_ordering import EquationOrdering, choose_ordering, nested_dissection
from .adaptivity import (
    element_stresses, zz_recovery_estimator, jump_residual_estimator,
    fixed_fraction_marking, threshold_marking, equidistribution_marking,
    RefinementRecord, refine_triangle_mesh_longest_edge, adaptive_refine_solve, arc_boundary,
)
from .mesh_optimization import (
    split_quads_to_tri3, element_areas, signed_element_areas, element_quality,
    quality_criterion, make_quality_criterion, zz1_error, make_zz1_criterion,
    swap_edges, zz_relative_error, make_zz_criterion, perturb_interior_nodes, optimize_mesh,
)

from .fracture import (fracture_parameters, fracture_rings, ring_spread, slit_rectangle_mesh, FractureResult,
                       crack_face_edges, crack_face_pressure_load, to_quadratic_mesh, crack_direction,
                       KinkResult, crack_tip_geometry, TipGeometry, thermal_initial_strain, crack_tip_rings)
from .interface_insertion import (insert_interfaces, interior_edges, InsertionResult, AdaptiveInterfaceInserter)
from .subcycling import solve_transient_explicit_subcycled
from .phase_field import (PhaseFieldFE, solve_bounded_spd, analytic_homogeneous_response,
                          run_displacement_control as phase_field_run_displacement_control)
from .homogenization import (UnitCell, engineering_constants, fibre_cell_mesh, hashin_shtrikman, laminate_stiffness,
                             orthotropic_solid, voigt_reuss)
from .viscoelasticity import MaxwellMaterial, ViscoelasticCell, ViscoelasticStructure, fit_prony
from .viscoplasticity import ViscoplasticCell, ViscoplasticMaterial, ViscoplasticStructure
from .bonded_cell import Bond, BondedCell
from .cracking import CrackingMaterial
from .phase_field_3d import PhaseFieldFE3D, shifted_nodes
from .cohesive_3d import CohesiveLaw3D, CrackedLaminateFE3D, DelaminationFE3D, split_interface
from .glassy_polymer import GlassyPolymerMaterial
from .phase_field_anisotropic import (orthotropic_stiffness, fibre_tensor, surface_energy as phase_field_surface_energy,
                                      kink_angle as phase_field_kink_angle)
from .phase_field_benchmarks import (BenchmarkRecord as PhaseFieldBenchmarkRecord, build_sent,
                                     run_sent, griffith_reference, convergence_study)
from .phase_field_dynamic import (lumped_mass as phase_field_lumped_mass, stable_dt as phase_field_stable_dt,
                                  solve_dynamic_explicit as phase_field_solve_dynamic_explicit,
                                  kalthoff_winkler, kw_crack_angles)
from .phase_field_adaptive import (quads_to_tris, mark_for_damage, refine_model as phase_field_refine_model,
                                   run_adaptive as phase_field_run_adaptive)
from .phase_field_delamination import (build_delamination as phase_field_build_delamination,
                                        lefm_reference as phase_field_lefm_reference,
                                        run_delamination as phase_field_run_delamination)
from .phase_field_sharp_interface import run_sharp_delamination as phase_field_run_sharp_delamination
from .phase_field_specimens import DelaminationSpecimen, RCurve
from .phase_field_tabulated import TabulatedPhaseFieldFE
from .phase_field_multi import Constituent, MultiPhaseFieldFE, mixture_response, remaining_stiffness
from .materials.cohesive_laws import (CohesiveLaw, BilinearCohesiveLaw, ExponentialCohesiveLaw, UserCohesiveLaw, ExtrinsicCohesiveLaw,
                                      energy_check as cohesive_energy_check)
from .contact_batch import ContactSet2D, candidate_pairs_2d, ContactSet3D, candidate_pairs_3d
from .contact_solvers import (lcp_lemke, lcp_active_set, lcp_projected_gauss_seidel, solve_lcp,
                              contact_complementarity_residual, solve_contact_static, solve_contact_dynamics,
                              solve_contact_newton, ContactResult, solve_contact_static_sparse,
                              ContactDynamicsInfo)
from .contact_hertz import (
    e_star, hertz_line_half_width, hertz_line_peak, hertz_line_pressure,
    wedge_load_from_a, wedge_half_width, wedge_pressure,
    indent_hertz_cylinder, indent_wedge, indent_profile, IndentResult,
)
from .mortar import dual_mortar_operator, MortarTie2D

__all__ = [
    "material", "damping", "mesh", "grading", "build_mesh", "geometry", "elements",
    "loads", "solver", "postprocess", "nonlinear_solver", "iterative_solvers", "adaptivity",
    "mesh_optimization", "contact_hertz", "fracture",
    "fracture_parameters", "fracture_rings", "ring_spread", "slit_rectangle_mesh", "FractureResult",
    "crack_face_edges", "crack_face_pressure_load", "to_quadratic_mesh", "crack_direction", "KinkResult", "crack_tip_geometry", "TipGeometry", "crack_tip_rings", "thermal_initial_strain",
    "insert_interfaces", "interior_edges", "InsertionResult", "AdaptiveInterfaceInserter", "solve_transient_explicit_subcycled",
    "PhaseFieldFE", "solve_bounded_spd", "analytic_homogeneous_response", "phase_field_run_displacement_control",
    "PhaseFieldBenchmarkRecord", "build_sent", "run_sent", "griffith_reference", "convergence_study",
    "phase_field_lumped_mass", "phase_field_stable_dt", "phase_field_solve_dynamic_explicit", "kalthoff_winkler",
    "kw_crack_angles", "quads_to_tris", "mark_for_damage", "phase_field_refine_model", "phase_field_run_adaptive", "phase_field_build_delamination", "phase_field_lefm_reference", "phase_field_run_delamination", "phase_field_run_sharp_delamination", "DelaminationSpecimen", "RCurve", "TabulatedPhaseFieldFE", "MultiPhaseFieldFE", "Constituent", "mixture_response", "remaining_stiffness",
    "Bond", "BondedCell", "CrackingMaterial", "PhaseFieldFE3D", "shifted_nodes", "CohesiveLaw3D", "DelaminationFE3D", "CrackedLaminateFE3D", "split_interface", "GlassyPolymerMaterial", "ViscoplasticCell", "ViscoplasticMaterial", "ViscoplasticStructure",
    "MaxwellMaterial", "ViscoelasticCell", "ViscoelasticStructure", "fit_prony",
    "UnitCell", "engineering_constants", "fibre_cell_mesh", "hashin_shtrikman", "laminate_stiffness", "orthotropic_solid", "voigt_reuss",
    "orthotropic_stiffness", "fibre_tensor", "phase_field_surface_energy", "phase_field_kink_angle",
    "ExtrinsicCohesiveLaw", "CohesiveLaw", "BilinearCohesiveLaw", "ExponentialCohesiveLaw", "UserCohesiveLaw", "cohesive_energy_check",
    "Material", "Section", "Section3D", "PlasticMaterial1D", "D_plane_stress", "D_plane_strain",
    "D_solid3d", "D_mindlin_plate", "EI_beam", "beam3d_rigidities", "beam3d_mass_props",
    "PlasticMaterialJ2", "NeoHookeanMaterial", "j2_radial_return_3d",
    "j2_radial_return_plane_stress", "neo_hookean_pk2_stress",
    "PlasticMaterialJ2Kinematic", "j2_radial_return_3d_kinematic",
    "D_shell", "shell_rho_matrix",
    "RayleighDamping", "ModalDamping", "FieldDamping",
    "CONSTITUTIVE_REGISTRY",
    "Mesh", "MultiBlockMesh", "line_mesh", "rectangle_mesh",
    "rectangle_with_hole_mesh_quarter", "rectangle_with_hole_mesh_quarter_full",
    "graded_partition", "geometric_partition", "partition_from_density", "rectangle_mesh_from_partitions", "weld_meshes",
    "mirror_mesh", "extrude_mesh",
    "hole_in_rectangle_mesh", "hole_in_rectangle_mesh_graded",
    "box_mesh", "box_with_hole_mesh", "plot_mesh_2d", "plot_mesh_3d", "plot_mesh_annotated",
    "Hole", "Fillet", "EdgeBias", "Notch", "GradingPlan", "MeshGradingError",
    "grading_plan", "grading_graded_partition", "growth_ratio_of_partition",
    "grade_for_growth_ratio", "threshold_field_size", "dist_max_for_growth_ratio",
    "DEFAULT_GROWTH_RATIO",
    "RectangleWithHole", "ROTATIONAL_DOF_ELEMENTS",
    "Element", "gauss_product", "Quad4PlaneStress", "Hex8Solid3D",
    "Quad4MindlinPlate", "Quad4Laplace", "Beam2DEulerBernoulli", "TrussTL2D", "TrussPlastic2D",
    "Beam2DCorotational", "Beam2DReissner", "GapContactPenalty", "Tri3PlaneStress", "Tet4Solid3D",
    "GapContactCurvedFriction", "Quad8PlaneStress", "Hex20Solid3D", "Tet10Solid3D",
    "Beam3DEulerBernoulli", "Beam3DCorotational", "Hex8PlasticJ2", "Tet4NeoHookean", "Tet10SolidTL",
    "Shell4MITC", "Shell4MITCCorotational", "Shell4Director", "Quad4Marguerre",
    "Tri6PlaneStress", "Hex8SolidBbar", "Quad4PlasticJ2PlaneStress",
    "Hex8PlasticJ2Kinematic",
    "NodeToSegmentContact2D", "NodeToSegmentContact2DFriction", "ContactSet2D", "candidate_pairs_2d", "ContactSet3D", "candidate_pairs_3d",
    "lcp_lemke", "lcp_active_set", "lcp_projected_gauss_seidel", "solve_lcp", "contact_complementarity_residual",
    "solve_contact_static", "solve_contact_dynamics", "solve_contact_newton", "ContactResult", "solve_contact_static_sparse", "ContactDynamicsInfo",
    "e_star", "hertz_line_half_width", "hertz_line_peak", "hertz_line_pressure",
    "wedge_load_from_a", "wedge_half_width", "wedge_pressure",
    "indent_hertz_cylinder", "indent_wedge", "indent_profile", "IndentResult",
    "dual_mortar_operator", "MortarTie2D",
    "NodeToSurfaceContact3D", "closest_point_on_triangle_3d", "find_contact_pairs_3d",
    "closest_point_on_segment_2d", "find_contact_pairs_2d",
    "ELEMENT_REGISTRY",
    "FESystem", "FEField", "FieldSeries", "NewtonOptions", "batch", "units",
    "export", "ReducedSystem", "coefficients", "recovery", "boundary", "convergence",
    "reverse_cuthill_mckee", "fill_in_count", "permuted_solve",
    "jacobi_preconditioner", "ssor_preconditioner", "incomplete_cholesky0",
    "grid_prolongation", "MultigridPreconditioner", "EquationOrdering", "choose_ordering", "nested_dissection",
    "preconditioned_cg", "jacobi_solve", "gauss_seidel_solve", "sor_solve",
    "structured_quad_hierarchy", "node_prolongation_matrix", "dof_prolongation_matrix",
    "restrict_prolongation_to_free_dofs", "galerkin_coarse_operator",
    "v_cycle", "multigrid_solve",
    "element_stresses", "zz_recovery_estimator", "jump_residual_estimator",
    "fixed_fraction_marking", "threshold_marking", "equidistribution_marking",
    "RefinementRecord", "refine_triangle_mesh_longest_edge", "adaptive_refine_solve", "arc_boundary",
    "split_quads_to_tri3", "element_areas", "signed_element_areas", "element_quality",
    "quality_criterion", "make_quality_criterion", "zz1_error", "make_zz1_criterion",
    "perturb_interior_nodes", "optimize_mesh", "swap_edges", "zz_relative_error", "make_zz_criterion",
]

__version__ = "1.2.0"
