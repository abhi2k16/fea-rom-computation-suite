# Changelog

All notable changes to `fea_engine` and `rom_engine`. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (`rom_engine` is pre-1.0, so minor releases may change behaviour).

## Unreleased

### Panel timing and regression checks
- Phase-field DCB / ENF / MMB (item 231 remainder, item 159). `PhaseFieldFE` accepts an element-wise `Gc` (array of length `n_elements`; PF-CZM rejects it), used for a weak interface band (`|y_c| <= band*ell` at `G_Ic`, bulk `bulk_factor*G_Ic`). New `fea_engine.phase_field_delamination` (`build_delamination`, `lefm_reference`, `run_delamination`; exported as `phase_field_*`): DCB, ENF and a displacement-ratio MMB with an LEFM reference from the elastic compliance method (`G = -1/2 amp^2 dK/da`; matches beam theory within 8% for DCB and ENF). Measured (mm-kN, E=135 GPa, G_Ic=0.28 N/mm, dy=h/4, ell=2dy): ENF peak load 0.998 of LEFM, DCB peak displacement 0.98 but peak load 0.81 of LEFM, and the DCB crack advanced only ~0.8 mm; MMB (ratio 1, dy=h/3) peaked at 0.52 of the LEFM load, so premature local damage at the point-loaded nodes is not resolved and MMB is not validated. The MMB mode ratio is indicative only (FE cross term reported as `G_cross`); it is not the force-controlled lever MMB of ASTM D6671. Tests in `tests/test_phase_field_delamination.py` (5, ~25 s). Runs are slow (DCB 107 s, ENF 244 s at the above resolution).
- Strength-controlled Kalthoff-Winkler (item 233). PF-CZM now works with the staggered driver and the explicit dynamic driver: `PhaseFieldFE.solve_damage` solves the nonlinear damage problem by Newton steps (bound-constrained SPD solve, energy line search); `kalthoff_winkler(..., model='PFCZM', ft=...)`. Verified: homogeneous peak equals f_t to 1e-3 for the unsplit and the stress-based driving force; with the spectral split the explicit energy ledger closes to 0.6 %. At the nominal 16.5 m/s (stress split, PF-CZM, h = 1 mm, ell = 1.5 mm) the strength acts as expected (2 GPa: no damage; 600 MPa: tip initiation then arrest; 300-480 MPa: initiation at 25-40 us, short branches, then a spurious horizontal crack along the ligament centre), but the branches never run to the plate edges, so the experimental crack pattern is still not reproduced. The stress split is not variational: its energy ledger does not close once damage is large (-0.70 of the external work at 66 m/s, ell = 3 mm).
- Kalthoff-Winkler at 16.5 m/s investigated (item 233). Finding: the spectral energy split damages the impacted block (Poisson tension under the compressive pulse), so the loaded block, not the notch tips, absorbs the energy. New `PhaseFieldFE(split='stress')`: Rankine-type driving force on the undegraded stress (`driving_force(eps)`), whole stress degraded, plane strain or stress, staggered and explicit drivers only (monolithic raises). With it the block stays undamaged and damage initiates at both tips at 25-40 us, but the cracks arrest after 3-8 mm of growth at h = 1 and 0.5 mm, ell = 0.75-4 mm, AT1 and AT2; the nominal-speed branch angle is still not reproduced. Tests: stress split driving force and staggered response, block-damage diagnosis in `test_phase_field_dynamic.py`.
- Acceptance re-check of roadmap items 170-197 (2026-12-22): new tests for 171 (retained energy against basis size), 173 (against an enforced-displacement fit, 1.8 % max), 174 (non-modal Krylov basis), 175 (selected-element count against linear-basis ECSW: fewer at tol 1e-3 only), 176 (equivalence with the quadratic manifold), 181 (against `solve_contact_lagrange_static`), 182 (non-matching cantilever against conforming meshes), 183 (two-block Hex8 flat contact), 186 (Latin-hypercube comparison), 187 (DEIM variant fails where contact-aware ECSW converges). New `cms.reduce_interface(..., groups=)` for local characteristic constraint modes (item 177). Not done: automatic slow-fast partition (a K_ii/M_ii gap rule picks the rotations), the remaining fixtures of item 184, and the rows marked partial.
- Item 218 timing through the package call: new `ECSW(..., reduced_forces_fn=fn)` / `EmpiricalCubature` option, `fn(elements, weights, Q) -> (r, B)`, a direct weighted reduced-force contraction used by `reduced_force` for 1-D, batched and chunked input (tangent unchanged; shape checked), for problems where every point depends on all r coordinates and the generic element-DOF path would build an (points, r, batch) density. `rom_engine/examples/cubature_online_package.py` times the 16-release panel through `EmpiricalCubature.reduced_force`: force equals the example's evaluator to 7e-17, 16-state batch 8.3 ms vs 9.3 ms for the example's own loop, single state 2.2 vs 2.4 ms (results in `rom_engine/docs/cubature_package_timing.json`). A first version with the generic state-batched point callback was correct but 16 times slower (0.112 s). New test in `test_batched_states.py`.
- Phase-field fracture track (roadmap items 229-234), `fea_engine`. **229/230** `phase_field.PhaseFieldFE`: coupled displacement/damage finite element on Tri3 and Quad4 (plane strain; plane stress with the unsplit energy), AT1 / AT2 / PF-CZM local energies, `g = (1-d)^2 + k`, history-field or bound-constrained (`d >= d_prev`) irreversibility, energy splits `none` / `amor` (volumetric-deviatoric) / `spectral` (Miehe, with the consistent tangent built from the eigen-projection derivative), internal length as input; vectorised assembly. Solvers via `step(..., solver=)`: `staggered` alternate minimisation (energy- and damage-change stopping rule, Newton in u, bounded damage solve) and `monolithic` Newton on (u, d) with an active set for the bound, an energy line search, a shifted Hessian when indefinite and an alternate-minimisation safeguard sweep when the step is tiny; `solve_bounded_spd` is an own sparse primal-dual active-set solver (the dense `contact_solvers.lcp_active_set` was checked and not reused: O(n^3)); `run_displacement_control` with step cut-back. Checks: gradient and all three Hessian blocks equal finite differences to 1e-8 for AT1/AT2/PF-CZM x three splits on a distorted mesh; a homogeneous bar reproduces the closed-form AT1/AT2 response to 1e-8 for both solvers and both irreversibility options; the surface energy converges to G_c x length at second order in h/ell (AT2: 1.041, 1.010, 1.0026 at h/ell = 1, 0.5, 0.25); damage is frozen on unloading; staggered and monolithic give the same SENT load-displacement curve (peak 0.57598 vs 0.57594 kN at n = 30, pre-peak curves within 2e-3 of the peak). Monolithic and staggered settle on different residual-force branches after the sudden failure step (0.019 vs 0.012 kN at u = 8e-3 mm, 3 % of the peak), the post-peak response is path dependent. **231** `phase_field_benchmarks`: `build_sent` / `run_sent` (SENT tension and shear, slit pre-crack), `griffith_reference` (K_I, K_II, J from `fracture_parameters` on the elastic solve, Griffith displacement and force), `convergence_study`, `BenchmarkRecord` (ell, h, h/ell, element, pre-crack treatment, functional, split, irreversibility, solver, tolerances, schedule, results; `to_json`). Measured (E = 210 GPa, nu = 0.3, G_c = 2.7 N/mm, plane strain, AT2 spectral, ell = 2h): tension, n = 30: peak 0.576 kN at u = 5.8e-3 mm (units mm, kN); the Griffith displacement is 4.71e-3 mm, the phase-field peak displacement 1.23 times that (0.87 of the Griffith force), fixed-ell convergence of the peak force 0.647, 0.627, 0.618 kN at h/ell = 1, 0.67, 0.5. Shear n = 30 takes 235 s (1828 staggered iterations). DCB/ENF/MMB phase-field cases and the Nine-circles problem are not done. **232** PF-CZM (Wu 2017, rational degradation, `a2 = -1/2`, monolithic solver only): the homogeneous peak stress equals f_t to 1e-4 and the notched-plate peak force is 0.25 kN = f_t x ligament within 2.4 % for two ell and two meshes; strength-aware nucleation (Kumar et al. 2020) is not implemented. **233** `phase_field_dynamic`: explicit central-difference phase-field fracture with lumped mass, Lanczos CFL step (`stable_dt`), prescribed-velocity boundary, one-pass staggered damage update (`damage_every`), energy ledger (kinetic + elastic + fracture - external work, boundary force from the equation of motion) and `kalthoff_winkler` (mm-N-tonne-s units, notch lines on grid lines, `kw_crack_angles`). Ledger error: 3 % at the end of the 1 us velocity ramp, below 0.5 % afterwards (below 0.3 % in the Kalthoff-Winkler runs). Kalthoff-Winkler at the nominal 16.5 m/s did NOT develop cracks within 85 us (h = 1, 0.5; ell = 1.5 h, 0.5 mm: damage only at the tips, dissipated 260-390 N mm); at 66 m/s (h = 2, 60-80 us) the two branches run at +-72.2 / +-70.6 deg (experiment about 70), and at h = 1 +-75 deg; the nominal case is not reproduced. **234** `phase_field_adaptive`: Rivara bisection of Tri3 meshes driven by the damage field and the crack front (`mark_for_damage`), nodal state transfer by edge interpolation and history inheritance (`refine_model`, exact for linear fields), each load step is redone after refinement so a sudden crack run is computed on a fine enough mesh (`run_adaptive`). SENT tension, ell = 0.1 mm, Tri3 (reference n = 46, 4232 elements: peak 0.5076 kN, fracture energy 1.932e-3 N mm): adaptive 1260 elements peak +1.0 %, energy +1.3 %; uniform 1152 elements +1.8 % / +8.7 %, uniform 1800 elements +1.4 % / +5.9 %. Tests: `test_phase_field.py` (27), `test_phase_field_benchmarks.py` (3), `test_phase_field_dynamic.py` (4), `test_phase_field_adaptive.py` (4). Limits: 2-D only; plane stress only with the unsplit energy; PF-CZM not staggered or dynamic; AT2 history-field damage solve in the dynamic driver is unconstrained (clipped); the dynamic and adaptive drivers are separate (no adaptive dynamics); no 3-D.
- Interface insertion and mixed-time integration (roadmap items 151, 153). `fea_engine.interface_insertion.insert_interfaces(nodes, elements, edges="all"|pairs|callable)` duplicates nodes along chosen interior edges of a 2-D mesh and builds `Cohesive2D` connectivity (the elements around a node are grouped through the edges that stay, so crack tips, boundary ends and branches split correctly; the plus side is on the normal side); `InsertionResult.to_multiblock()`, `.expand()`. `AdaptiveInterfaceInserter` (part 2) tests the criterion beta = sqrt((T_n/sigma_n)^2 + (T_s/sigma_s)^2) >= 1 on candidate edges from a traction callback, splits them, renumbers the remaining candidates and existing interfaces, and copies displacements and velocities to the new nodes; the caller rebuilds the `FESystem`. New `ExtrinsicCohesiveLaw` starts at the bulk traction (scaled to the criterion), linear softening, secant unloading, `state_from_traction`. `fea_engine.subcycling.solve_transient_explicit_subcycled(fes, mat, load, T, dt, m, fast_nodes)`: nodal-partition subcycling (fast nodes at dt/m, slow at dt, linear time interpolation of slow displacements, fast-element-only evaluations, states committed at the owning rate). Checks: all-edges insertion gives independent elements; patch test with stiff interfaces reproduces the intact plate to 1e-4; the adaptive inserter reproduces one-shot insertion; a bar opened by one extrinsic insertion dissipates G_c within 5 %; subcycling with m = 1 equals the ordinary explicit driver to 1e-12, with m = 4 it ends 5.5 % from the all-fast run at 62.5 % of the element evaluations (half of this strip's elements are fast), the free-wave energy stays bounded for m = 2 and 4. Limits: 2-D, Quad/Tri bulk with `Cohesive2D`; two step levels; the interface force on slow nodes is held constant over the slow step; no rotational-DOF cohesive variant; the adaptive part does not yet rebuild only the affected assembly (full rebuild) and was only exercised on a 1-D bar; subcycling not yet combined with the cohesive delamination benchmark or the reduced-model track.
- Reduced-model track for explicit cohesive-fracture analysis (roadmap items 154, 155, 156, 158), all in `rom_engine`, solver-independent (callbacks and arrays): `domain_split.split_elements` (reduced / full-order domains by mask, predicate or score with a target ratio; interface DOFs stay full-order; forced-full DOFs and elements), `explicit_reduced_dynamics.ReducedExplicitIntegrator` (central difference with the acceleration Phi [Phi^T M Phi]^-1 Phi^T (f_ext - f_int), small matrix factored once; exact-force mode or projected-force mode for `ECSW.reduced_force`; `stable_step`, `step_operations`), `adaptive_rom.AdaptiveROMController` (full-order training, snapshots, POD + ECSW rebuild via `pod_ecsw_builder`, `FixedInterval` / `IndicatorPolicy` / `CallablePolicy` refresh, participation level xi, logged parameters and increment counts), `history_recovery` (`GappyRecovery` with cached projector, `CatchUpRecovery`, `RefreshRecovery`, cost reports, `recovery_error`). 13 tests in `rom_engine/tests/test_reduced_track.py` on a cubic-spring chain: the identity basis reproduces the plain central difference to 1e-12, the reduced mode equals the full mode to 1e-10, the adaptive controller (100 full-order increments, then 200 reduced) ends 6e-4 from the full-order run, catch-up error falls with the rate and is exact at rate 1. Not yet tried: the cohesive delamination problem itself (needs the full-order domain to hold the interface elements and a mixed-time driver, item 153), and the 16-release timing of item 218.
- Softening-interface robustness (roadmap item 228), resolved by diagnosis: the failing opening-controlled DCB (100 mm, strength 60 MPa, G_Ic 0.28 N/mm, 0.83 mm elements) has a genuine limit point of the discrete path at the first failure of the crack-front point: Newton converges in 2 iterations per step up to it and fails for any smaller increment (25 sub-steps tested), the tangent has one negative eigenvalue in a global arm-bending mode, and refining the mesh to 0.4 mm moves the failure earlier. With the interface strength lowered to 30 MPa (strength reduction, Turon et al. 2007) the plain rate-independent law with the consistent tangent follows the whole propagation (no viscosity, no smoothing); peak load 0.94 of the compliance-method LEFM load, load falling as the crack grows. `delamination.graded_x` (graded DCB mesh), `dcb_model(x_coords=, t_n=)` (info gives `l_cz`, `ligament`), `cohesive_zone_report(fes)` (measured process-zone length and element count). Options kept from the earlier attempt: `BilinearCohesiveLaw(smoothing=, closure_width=, irreversibility_smoothing=, viscosity=, residual_stiffness=, tangent_mode=)`; they help partially (smoothing reached 2x further; with viscosity 0.05 the 50 mm specimen completes) but do not pass the limit point on the 100 mm specimen. Tried and removed: dissipation-based path following (bordered Newton, Gutierrez 2004 / Verhoosel et al. 2009): its constraint gradient is zero before the next damage onset, so the first dissipation step is singular and it stalled at 0.25 G_c per mm; it needs the hybrid arc-length switch of the papers.
- Cohesive-fracture track, part 2 (roadmap items 152 partly, 228 partly, 159 first part): `solve_transient_explicit_nonlinear(..., callback=, ledger=True, dissipation=)` adds a per-step hook (return True to stop) and an energy ledger (kinetic, internal and external work, dissipated, strain, balance); `elements.cohesive.cohesive_dissipated_energy` and `BilinearCohesiveLaw` now track dissipated energy per area. `BilinearCohesiveLaw` gained `residual_stiffness`, `viscosity` (Gao-Bower style, per committed step) and `tangent_mode` (`consistent`, `secant`, `adaptive`, `clipped`). New `fea_engine.delamination`: `dcb_model`, `run_dcb`, beam-theory references for DCB and ENF. Measured: a rate-independent consistent-tangent Newton cycles over the softening onset in the DCB (opening control, arc length also fails); the secant and clipped tangents did not cure it (secant is not a contraction in softening); viscosity 0.3 completes the run and gives a peak load 12 % above the compliance-method LEFM load (60 elements, about six per cohesive zone). Not done: ENF/MMB models, adaptive substepping, internal/artificial energy terms beyond the balance residual.
- `fea_engine.elements.cohesive.Cohesive2D` and `fea_engine.materials.cohesive_laws` (roadmap items 149, 150): zero-thickness 2-D cohesive interface element (nodes 0,1 on the minus face, 2,3 on the plus face, Lobatto or Gauss integration, optional current-configuration frame, zero mass, `critical_stiffness` for explicit steps, path-dependent state advanced by `commit_all_states`) and a law library: `BilinearCohesiveLaw` (quadratic or max-stress onset, power-law or Benzeggagh-Kenane propagation, irreversible damage, penalty closure), `ExponentialCohesiveLaw`, `UserCohesiveLaw`, `energy_check`. Verified: area under each single-mode curve equals G_c (1e-4), proportional mixed-mode loading dissipates the B-K / power-law G_c (2e-3), assembled two-block stacks dissipate G_Ic and G_IIc (3 %), tangent equals the force finite difference. 28 tests in `tests/test_cohesive.py`. Mixed-mode onset uses the current mode ratio; a fully failed interface has zero stiffness (see roadmap item 228 for solver robustness).
- `fea_engine.fracture` initial (thermal) strain and body force (roadmap item 240): `fracture_parameters(..., initial_strain=(n_nodes, 3), body_force=(n_nodes, 2))` with the Shih-Moran-Nakamura volume terms `integral q [-b_i u_i,1 + sigma_ij eps0_ij,1] dA` (and the same with each auxiliary field for K_I, K_II and T); the stress and W use the mechanical strain `eps - eps0`. `thermal_initial_strain(alpha, dT, nu, plane_strain)` builds the nodal strain. The volume terms run over the whole support of q, tip elements included, using a graded (quadrilaterals) or collapsed (triangles) rule towards the tip, because the integrand behaves like `r^(-1/2)` there. Measured with exact fields: a Williams field (K_I = 3) plus the stress-free thermal expansion of a linear temperature field (eps0 = a x, a = 0.004): K_I = 3.0005 at 40 x 40 elements and 3.0001 at 80 x 80 (plane stress and plane strain), against 1.86 (plane stress) and 1.63 (plane strain) without the terms; J is within 1.5 % at 40 x 40 and 0.5 % at 80 x 80 (the J error falls more slowly than the K error), T within 0.002 of zero; a rotated crack (0.6 rad) gives the same. Body force: a Williams field plus a manufactured field with sigma_22 = -b y and body force b in y gives K_II = 0.0003 at 40 x 40 (true value 0), against -0.665 without the terms, K_I and J unaffected. Not covered: inertia terms, a temperature field that is not expressed as an initial strain, 3-D. FE solutions with real thermal loads were not run (no reference solution); the terms were verified on constructed exact fields only. Tests: now 35 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` curved 2-D cracks (roadmap item 241): `crack_tip_geometry(nodes, elements, tip, radius)` returns `TipGeometry(angle, curvature, n_points)` by fitting a parabola through the tip to the free (crack-face) edges within `radius`; `fracture_parameters(..., angle="auto")` measures the tip tangent and the curvature that way, records `FractureResult.curvature_ratio = |kappa| r_outer`, and issues a `RuntimeWarning` above `max_curvature_ratio` (default 0.15). Curvature is handled by using the tip tangent with the straight-crack auxiliary fields; the curvature correction terms were not implemented because the measured errors are small. Reference: the energy release rate from the change of f.u under fixed load when the crack is extended by one element each side (central difference over the path length), on a parabolic slit y = c x^2 made by shearing a slit mesh. Results (2 x 6 plate, 2a = 0.8 start): c = 0.25 (kappa = 0.47, tip angle 11.3 degrees, measured 11.35 degrees and kappa 0.49 on 40 x 120 elements): J = 0.001437, K^2/E' = 0.001472, G from compliance = 0.001439 (J within 0.2 %, K^2/E' within 2.3 %), K_I = 1.184, K_II = 0.265; the straight crack on the same mesh gives J = 0.001477 and 0.001483 from compliance. On 80 x 240 elements, J against compliance: +0.13 % (c = 0), -0.1 % (0.1), +0.27 % (0.25) and +1.0 % (0.5, |kappa| r_outer = 0.24); K_II changed by 4 % between the two rings at c = 0.25 and 0.5. Parabolic cracks, symmetric loading only; the crack-face finder for pressure loads still needs straight faces. Tests: now 30 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` crack-direction criteria (roadmap item 226, two of the three planned criteria): `crack_direction(K_I, K_II, criterion="mts"|"gmax")` returns `KinkResult(angle, K_eq, criterion)` (angle in radians counter-clockwise from the current crack direction, so positive K_II gives a negative angle; `degrees`, `global_direction(crack_angle)`), and `FractureResult.kink(criterion)` applies it to a computed result. `mts` is the maximum hoop stress criterion in closed form (Erdogan and Sih 1963); `gmax` maximises the energy release rate of an infinitesimal kink with the closed form of Hussain, Pinkus and Rubinstein (1974). Checked: pure mode II gives 70.529 degrees and K_eq = 2/sqrt(3) K_II (hoop stress, exact) and 75.236 degrees (maximum energy release rate; the literature value is 75.2); the two criteria differ by under 1 degree at K_II / K_I = 0.05 and by 4 degrees at K_II / K_I = 1 (53.1 against 57.3 degrees); mirror symmetry holds. The K_II = 0 criterion is not implemented (`NotImplementedError`): it needs the Amestoy-Leblond kink functions, and a version written from memory gave 90 degrees instead of the known 77.3 for pure mode II, so it was not used. Mode III and K_I < 0 are not handled. Tests: now 27 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` second-order elements (roadmap item 243): `fracture_parameters`, `crack_face_edges` and `crack_face_pressure_load` accept Quad8 and Tri6 meshes (the package's own node order, mid-edge nodes last; 3 x 3 Gauss on Quad8, a six-point degree-4 rule on Tri6; quadratic crack-face edges with consistent loads); `to_quadratic_mesh(nodes, elements)` adds mid-edge nodes to a Quad4 or Tri3 mesh and keeps a slit open. Crack-face edges must have the mid node at the middle (no quarter-point or curved faces). Measured, exact field (K_I = 3, K_II = 1, T = 5) at 20 x 20: Quad4 K_I error 1.2e-4 and T error 1.4e-3, Quad8 1.3e-5 and 1.6e-4, Tri6 1.1e-4 and 6e-5. Centre-cracked plate (width 2, height 6, 2a = 0.8): K_I = 1.2300 with 9,952 dofs (Quad4, 40 x 120), 1.2310 with 7,552 dofs (Quad8, 20 x 60), 1.2329 with 9,952 dofs (Tri6, 20 x 60) and 1.2188 with 2,576 dofs (Quad4, 20 x 60); T agrees to 0.002 between them. Pressure-only against remote-tension identity holds for Quad8 and Tri6 to 1e-3 in K and J and 3e-3 in T. Tests: now 24 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` T-stress (roadmap item 242): `FractureResult.T` (T-stress, from a third interaction integral with the field of a unit point force along the crack at the tip; `T = E' I`) and `FractureResult.biaxiality(a)` = `T sqrt(pi a) / K_I`. Derived symbolically (the auxiliary displacement was checked compatible). The same circle integral returns `-s` for a uniform `sigma_22 = s`, so the extraction is `sigma_11 - sigma_22` of the regular tip field; with a pressure on the crack faces `fracture_parameters` subtracts `p(0)` (a first version without this correction gave a T off by exactly the pressure, found by the plate identity test). Measured: an exact field (K_I = 3, K_II = 1) plus uniform `sigma_11 = 5` returns T = 4.9986 at 40 x 40 elements (plane stress and plane strain, rotated crack within 0.6 %), K unchanged; centre-cracked plate (width 2, height 6) T/sigma = -1.133 for 2a/W = 0.4 and -1.028 for 2a/W = 0.2 (the infinite-plate value is -1), ring spread under 0.1 %; a plate with pressure on the faces and free ends gives the same T as remote tension. The published finite-width T values were not looked up, so the two plate values are measurements, not validated against a table. Tests: now 18 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` loaded crack faces (roadmap item 239): `fracture_parameters(..., face_pressure=None | number | callable(x1))` adds the boundary term `-integral q t_i u_i,1 ds` (and the same with the auxiliary field for K) for a pressure on straight crack faces; `crack_face_edges` finds the slit-face edges and `crack_face_pressure_load` builds the consistent nodal load. The auxiliary term, which behaves like `r^(-1/2)`, is integrated after the substitution `r = r_far tau^2` on the edge that touches the tip (an 8-point Gauss rule gave a 4 % error in K_I before this). Measured: on the centre-cracked plate (40 x 120 elements), a plate with free ends and pressure 1 on the faces gives K_I = 1.229816 and J = 0.001476175964873 against K_I = 1.229806 and J = 0.001476175964874 for remote tension 1 with free faces (an exact identity of the two loadings); omitting the term gives K_I = 0.568. The Williams field (K_I = 3) plus a uniform stress is recovered as K_I = 3.0000 for plane stress and plane strain (without the term, off by more than 30 %). Pressure only, straight faces; shear on the faces and curved faces are not covered. Tests: now 13 in `fea_engine/tests/test_fracture.py`.
- `fea_engine.fracture` (roadmap item 225): `fracture_parameters(nodes, elements, U, tip, E=, nu=, angle=, plane_strain=, r_inner=, r_outer=)` returns `FractureResult` (J by the domain integral, K_I and K_II by the interaction integral with the unit Williams fields, J from K as a consistency check); `fracture_rings` and `ring_spread` for several ring pairs; `slit_rectangle_mesh` builds a Quad4 rectangle with a straight slit crack (edge or interior, tips reported). 2-D, linear elastic, isotropic, plane stress or strain, Quad4 and Tri3, traction-free crack faces; the crack must be modelled as a slit. Measured: the integrals recover an imposed exact mixed-mode field (K_I = 3, K_II = 1.2) to 4 digits at 40 x 40 elements, plane stress and plane strain, for crack directions 30 degrees, -0.9 and 2.0 rad (within 2 %, K_II within 4 %); on a finite-element centre-cracked plate (width 2, height 6, 2a = 0.8, 40 x 120 elements) K_I = 1.230 at both tips against 1.243 from the Tada-Paris-Irwin finite-width factor (-1.1 %), ring spread 0.02 %, K_II zero, but J and K^2/E' differ by 2.4 % on that solution. Tests: `fea_engine/tests/test_fracture.py` (8). Not covered: 3-D fronts, curved cracks, graded or nonlinear materials, pressurised crack faces.
- Cost estimate for polynomial/tensor against hyper-reduced evaluation (roadmap item 220): `polynomial_ops(r, degree, batch, form="tensor"|"unique")`, `hyper_reduced_ops(r, m, batch, products, pointwise)`, `panel_cubic_products(r, m)`, `lepage_quadratic_ops` / `lepage_crossover(r)` (the paper's closed forms, `16 b r m - b r` against `2 b r^3 + b r^2 - b r`, m <= floor(r(2r+1)/16): 51, 202, 1256 for r = 20, 40, 100), `crossover_points`, `time_evaluation` and `compare_evaluation_cost` (predicted against measured winner, with a 10 % tie band and an explicit MISMATCH flag). These are operation counts, not timings. On the 56-coordinate Marguerre panel with 897 points the counts give 3.7 M operations (cubic polynomial) against 9.3 M (direct) per state, so they predict the polynomial at every batch size; the recorded run agrees for one release (2.69 ms against 4.15 ms) but the 16-release run was a tie (15.7 ms against 15.2 ms, direct 3.5 % faster), which the counts cannot see. The pointwise count (20 per point) is an estimate by inspection. The paper's own component list does not add up to its stated total in the low-order terms; `lepage_quadratic_ops` reproduces the stated total. Tests: `rom_engine/tests/test_cost_estimate.py` (9).
- `ecsw_weights(..., method="lh"|"greedy"|"qr", max_iterations=None, w0=None, snapshot_stride=1, block=None)` and the same options through `ECSW.fit` / `fit_batched` (roadmap items 219 and 157). `"lh"` is the unchanged default. `"greedy"` is the selection of Lepage et al. 2026 (largest correlation, then a small NNLS on the chosen set). `"qr"` reuses the incremental thin QR of `EmpiricalCubature` and falls back to `"lh"` (reported in `info['fallback']`) on dependent columns. `max_iterations` is an iteration limit, `w0` starts from an earlier support (`lh`, `greedy`), `snapshot_stride` with `block=r` fits on every k-th snapshot but reports the residual on all rows. `info` now carries `method` and `seconds`. Measured on the 48 x 48 panel (2,304 elements, r = 8, 60 snapshots, one machine, one basis; `examples/ecsw_selection_benchmark.py`): at tol 1e-6, `lh` 100 elements in 0.40 s, `greedy` 100 in 0.90 s, `qr` 95 in 0.08 s, held-out force error 2.4e-6 / 2.4e-6 / 2.0e-6. `qr` can choose a different support and was not always smaller or more accurate (tol 1e-2: 23 elements, error 8.4e-3 against 24 and 6.7e-3). Tests: `rom_engine/tests/test_ecsw_selection.py` (22).
- `ECSW` / `EmpiricalCubature` batched reduced states (roadmap item 218): `reduced_force(Q, chunk=None)` and `reduced_tangent(Q, chunk=None)` accept a column batch `Q` of shape `(r, B)` and return `(r, B)` and `(B, r, r)`; 1-D input keeps the old shapes. By default a batch loops over columns with the existing callbacks (no speed-up, nothing to change). With `state_batched=True` the batched element callbacks take `U_local` `(E, ndof, b)` and return `(E, ndof, b)` / `(E, ndof, ndof, b)`, one call per chunk. `chunk` bounds memory (tangent storage is `B r^2`). Tests: `rom_engine/tests/test_batched_states.py` (13). Speed-ups are not yet measured through the package; the earlier 16-release timings came from `examples/cubature_online.py`.
- Added direct point and cubic timing examples for the condensed panel, with a comparison of four point budgets.
- Matched the ROM package license notice to the repository license. The operator-inference regression now checks static equilibrium and least-squares optimality independently while retaining both projection error bounds.

### Changed (rom_engine, empirical cubature)
- Point selection now updates a thin QR factorization for additions and removals. The weight solver reports QR orthogonality and the smallest relative pivot. The scaling example includes a comparison against the previous full least-squares fit.

### Added (Wave 19, item 164)
- Added positive empirical cubature for scalar and force integrands in `rom_engine.cubature`, including the `hyper_reduction_curve` solver interface and ECSW-compatible reduced force and tangent evaluation.
- Added `Quad4Marguerre.cubature_data` for selected membrane points with separate exact bending/shear blocks. See `rom_engine/examples/cubature_panel.py` for a held-out comparison.

### Added (rom_engine, model-design tools; roadmap Wave 19, item 169)
- In `validation.py`, after Oliver et al. 2017, Section 5: `apriori_projection_error(snapshots, basis, sizes, weights=None, M=None, rows=None)` (per-snapshot projection error against basis size, maximum and mean, Eqs. 69-70; inner product from a weight vector, a matrix or the basis itself; per-row-block errors with the diagonal block of `M`); `time_integrated_error(y_rom, y_ref, t=None)` (Eq. 71, trapezoidal, non-uniform `t` allowed), also as `norm="rel_time"` in `validate_rom` and `convergence_study`; `hyper_reduction_curve(G, b, tolerances, solver=None)` (points and training residual per tolerance for ECSW or any solver with the same signature); `plateau_size(study)` (the paper's "Optimal Quadrature Number": smallest tested size from which the error stays within 10 % of its minimum, with a `confirmed` flag); `design_abacus(mode_study, point_studies, tol)` (Section 5.3: admissible error to mode count to point count and speed-up, from tested grids only). `convergence_study` gained `timing=False` (records the speed-up per size when True; default behaviour unchanged). Tests: `rom_engine/tests/test_model_design.py` (6).

### Added (rom_engine, partitioned POD; roadmap Wave 19, item 162)
- `pod.PartitionedPodBasis().fit(snapshots, domains=..., regimes=..., n_modes=..., energy_threshold=..., weights=None)`: separate POD bases for disjoint row blocks (domains) and ordered column blocks (regimes) of one snapshot matrix, combined into one orthonormal basis that is block-diagonal over the domains and ordered regime by regime (Oliver et al. 2017, Section 3.2.2, Eqs. 36-47). Per domain, each regime's snapshots are projected onto the orthogonal complement of the earlier regimes' basis (with a second re-orthogonalisation pass) before their SVD, so a regime already spanned adds no mode. Truncation per block (number or dict keyed by (domain, regime), domain, regime or "default"); singular values below `rank_tol` times the block's largest unprojected singular value are never kept; optional positive per-row weights (orthonormal in the weighted inner product; a full mass matrix is not accepted because it couples the domains). Provides `project`, `expand`, `block`, `summary`, `orthonormality_error` and `reconstruction_error(by="domain" | "regime")`; works as a `GalerkinROM` basis. Tests: `rom_engine/tests/test_partitioned_pod.py` (6: structure, orthonormality and exact reproduction on a matrix with known per-domain ranks; zero modes for a spanned regime; agreement with `PodBasis` with and without weights; truncation lookup; refusals).

### Added (rom_engine, ROM error decomposition)
- `rom_diagnostics.decompose_rom_error(galerkin_rom, surrogate_rom, u_fe, dt, ...)`: splits the error of a surrogate-force nonlinear ROM against a full-order trajectory into representability `u_FE - V q_FE` (mass-weighted projection), Galerkin dynamics `V q_FE - u_G` (exact projected-force ROM) and force approximation `u_G - u_S`, with both reduced models started from the same reduced state and integrated by the same method (`newton_newmark`, `rk4` or `solve_ivp`). Reports relative RMS and maximum errors per component in the mass or Euclidean norm, normalised modal errors, the round-off residual of the telescoping identity, the mass-norm relation `||total||^2 = ||representability||^2 + ||in-span||^2`, and the same split for any output (`output_fn`). The dynamics / force split is path dependent and is not an orthogonal decomposition. `SurrogateForceROM(galerkin_rom, force_model)` is an `IntrusiveNonlinearROM` that keeps the Galerkin ROM's matrices and integrators and replaces only the restoring force (NumPy integrators only). Tests: `rom_engine/tests/test_rom_diagnostics.py` (7, on a cubic spring chain: identity and mass-norm relation to round-off, zero force component for an exactly identified surrogate, zero representability and dynamics components on the complete basis).

### Added (fea_engine, batched shallow-shell kernels)
- `Quad4Marguerre` implements the batched-kernel protocol (`supports_batch`, `internal_force_batch`, `tangent_stiffness_batch`; same formulas as the per-element methods, which stay the reference). New opt-in element attribute `batch_uses_geometry = False`: `FESystem` then passes only the connectivity and DOF map to the batched kernels instead of the generic isoparametric geometry precompute, which refuses a 2-D shell element embedded in 3-D. No other element changes path. On a 24 x 24 curved panel the batched force agrees with the element loop to 7e-16 (tangent 2e-15) and is about 45 times faster. Tests added to `tests/test_shell_marguerre.py` (2 new).

### Added (rom_engine, exact membrane condensation, closed-form STEP, output-oriented mode selection)
- `membrane_condensation.ExactMembraneCondensation(K, M, f_int, inplane, basis)`: full-order static condensation of the in-plane DOFs against a reduced transverse basis. The in-plane field is slaved by one linear solve, a*(eta) = -K_aa^-1 f_a(0, T eta), exact for von Karman / Marguerre models whose in-plane force is affine in the in-plane DOFs (`max_iter > 1` iterates otherwise). Provides `field`, `linear_field`, `force` (exactly condensed reduced force), `project`, `K_red` (Schur complement) and `M_red` with the linear in-plane inertia correction Z^T M_aa Z, plus `frequencies_hz`. Tests: `rom_engine/tests/test_membrane_condensation.py` (5, on a clamped curved Quad4Marguerre panel: in-plane equilibrium after one solve, K_red equals the linearised condensed force, the condensed force is exactly cubic, the inertia term restores the linear frequencies).
- `exact_step.exact_cubic_step(force_fn, K_r, scales)`: closed-form enforced-displacement identification of an exactly cubic reduced force (singles, pairs and triples of unit enforced displacements in scaled coordinates; one evaluation per polynomial term, no least squares, no design matrix), returned as a `PolynomialModalROM`; `heldout_error` checks it. Exact to round-off for a cubic force, independent of the probe scales. Tests: `rom_engine/tests/test_exact_step.py` (4).
- `output_mode_selection`: `linear_output_gradient` (exact gradient of a linear-plus-quadratic output by central differences on unit vectors), `output_contributions` (A_il = (g . phi_i)(phi_i^T M u_l) over a library of shapes), `rank_modes`, `missed_signal` (long-window RMS of the output signal carried by the omitted modes, relative to the full signal, with a weak-output floor) and `select_mode_count` (smallest basis whose library median, maximum or percentile of the missed signal meets a threshold). Linear only: it measures the span deficit of a basis, not nonlinear coupling. Tests: `rom_engine/tests/test_output_mode_selection.py` (4; the measure equals the simulated long-window RMS of the omitted modes).

### Added (fea_engine, nonlinear shallow shells)
- `Quad4Marguerre` is an experimental four-node Marguerre–von Kármán shallow-shell element with five DOFs per node and MITC4 transverse shear. It is exported from `fea_engine` and `fea_engine.elements` and registered as `quad4_marguerre`. It provides strain energy, analytic internal force and tangent, consistent mass, and top and bottom surface strain recovery. The static checks include curved-strip and cylindrical-roof benchmarks. The finest roof mesh gave 0.27% RMS load-path error. The original limit-deflection criterion missed by the recorded reference-marker convention. Package tests include a regression for checkerboard instability under compression. Full panel transient qualification is pending. See the [user guide](USER_GUIDE.md#s-13-marguerre).

### Fixed (fea_engine, hole_in_rectangle_mesh)
- `hole_in_rectangle_mesh` and `hole_in_rectangle_mesh_graded` left stray boundary nodes on the shared rays (non-conforming mesh) when the hole centre gave the four quadrants unequal extents. All four quadrants now use one near-hole block of size `min(a_+, a_-, b_+, b_-)` and extend from it to their own edges, so shared rays carry identical nodes. Node and element counts for such positions change; the symmetric case is unchanged. Regression test in `fea_engine/tests/test_mesh_grading_generalized.py`.

### Added (rom_engine, cached contact-condition indicator)
- `ContactConditionIndicator(K, B, f, weights=(1, 0, 0), max_dense_bytes=1e9)`: the indicator of `contact_condition_indicator` (kept unchanged as the reference) with the force estimate `(B^T)^+ (K u - f)` prepared once and only when `a2` or `a3` is nonzero, by the cheapest exact route: `identity` and `selection` need no solve, `normal_equations` is one sparse LU of `B B^T` for a sparse full-row-rank `B` (checked on random vectors), `dense_pinv` caches the dense pseudo-inverse otherwise (refused above `max_dense_bytes`). Accepts trajectories `(n, T)` (sum over the columns, per-step `f` and `c` allowed); `for_parameter(c_of_p)` gives the `indicator(p, u)` for `greedy_contact_sampling`. Tests: `rom_engine/tests/test_contact_indicator.py` (37); timing: `rom_engine/tests/contact_indicator_timing.py`.

### Added (rom_engine, greedy contact sampling for trajectories)
- `greedy_contact_sampling`: `fom_solve` may return trajectories `(n, T)` and `(m, T)` (columns concatenated in selection order); new keywords `rel_tol` (stop when the largest indicator is at most `rel_tol` times the largest after the first round: Algorithm 2 line 15 of Balajewicz et al., read as `<=` because the printed `>` is most likely a typo) and `pass_round` (calls `make_rom(U, L, n_iter)`); `GreedyContactHistory` gained `n_columns` and `stop_reason`. New helpers `trajectory_indicator` (sums a single-state indicator over the time steps) and `linear_basis_schedule(p_first, p_last, n_last)` (the report's `p = floor(2 + (n - 1) 98/9)` is `linear_basis_schedule(2, 100, 10)`). Vector snapshots, `tol` and the two-argument `make_rom` behave as before. Tests added to `rom_engine/tests/test_contact_greedy.py` (10 new, 13 in all).

### Added (rom_engine, dynamic contact ROM)
- `ContactROM.solve_dynamic(force, c, dt, n_steps, u0=None, v0=None, scheme="bdf2", warm_start=True, lift=True)`: reduced BDF2 contact dynamics on `M_r = U^T M U`, `A_r`, `B_r` (new optional `M=` argument of `ContactROM`; the static interface is unchanged). The two effective reduced matrices and their LCP matrices are factored once; the previous step's active set warm-starts the next LCP (`lcp_active_set` and `solve_lcp` gained an optional `active0`). Every step's reduced contact conditions are verified (relative tolerance 1e-4); a violation, or a failing LCP, stops the loop and is reported (`ok`, `failed_step`, `message`, rows from that step NaN). Returns `ContactROMDynamicResult` (reduced and lifted displacements, multipliers, gaps, velocities, iteration counts, `kkt_residual`). Tests: `rom_engine/tests/test_contact_dynamic_rom.py` (13).

### Added (fea_engine, BDF2 contact dynamics)
- `solve_contact_dynamics(..., scheme="bdf2")`: second-order BDF2 time stepping (BDF1 first step; general sparse or dense `M`, `K`, `B`; both effective matrices factored once; contact enforced at every step). `scheme="two_step"` (the default) is unchanged. New keywords `scheme`, `return_info` (adds a `ContactDynamicsInfo` with the velocities, the per-step iteration counts and, if a contact solve failed, the step, reason and suggestion; rows from the failed step on are NaN), `route`, `fallback`; `method="pdas"` (BDF2 only) solves each step with `solve_contact_static_sparse` and warm-starts from the previous active set. Not contact-stabilised: an impact test shows BDF2 gaining up to 0.7% above the initial energy during the impact. Newmark is not provided. Tests: `tests/test_contact_dynamics_bdf2.py` (14).

### Added (fea_engine, scalar Laplace / Poisson element)
- `Quad4Laplace` in new `elements/scalar.py` (registry key `quad4_laplace`, exported from `fea_engine` and `fea_engine.elements`): 4-node bilinear scalar-field element, one DOF per node (named `"u"`), for `-div(k grad u) = q` (membrane, steady heat conduction) and, with the mass matrix, the wave and heat equations. Generic Gauss loop; `stiffness` takes a scalar `k` or a 2 x 2 matrix, `mass` / `lumped_mass` (HRZ) a scalar or 1 x 1 density, `source_vector` the consistent load of a source (scalar or nodal values). Not a plane-stress subclass. Tests: `tests/test_quad4_laplace.py` (17). Triangles, hexahedra, variable coefficients and flux recovery are not provided.

### Added (fea_engine, sparse unilateral contact solver)
- `solve_contact_static_sparse(K, f, B, c, route="auto", active0=None, fallback=False, max_iter=100, tol=1e-10, max_dense_bytes=1e9)` in `contact_solvers.py`: primal-dual active set (semismooth Newton) for sparse `K` without forming `B K^-1 B^T`. Optional routes: `"reduced"` (B selects nodes, e.g. `B = I`), `"saddle"` (general sparse B, saddle system with the active rows), `"condensed"` (the existing dense routes); `"auto"` picks `reduced` or `saddle` and never `condensed`. A failing route (cycling, iteration limit, singular saddle system, route not applicable) returns `converged=False` with `reason`, `message` and `suggestion` (the next route, with the dense route's memory estimate); `fallback=True` follows the suggestions (the dense route only if it fits `max_dense_bytes`). Warm start by `active0` (the previous result's `active_mask`). `ContactResult` gained optional fields `route`, `reason`, `message`, `suggestion`, `active_mask`, `fallbacks` and the alias `ok`; `solve_contact_static(..., method="pdas")` calls the new solver. Existing functions and defaults unchanged. No convergence guarantee for stiffness matrices that are not M-matrices (the failure flag exists for that). Tests: `tests/test_contact_solvers_sparse.py` (28); timing: `tests/sparse_contact_timing.py`.

### Added (documentation and examples, contact module)
- A "Contact module" section in `README.md`, `fea_engine/README.md` and `rom_engine/README.md` (modules, elements and methods added or changed, measured claims, gallery figures, tests), replacing the earlier callouts.
- `USER_GUIDE.md`: two new chapters after "Nonlinear analysis", "Unilateral contact: exact solvers, dynamics and contact ROMs" and "Batched nonlinear element kernels and vectorised assembly" (code in both was run in the sandbox), plus rows in the ROM chooser, the quick decision guide and the performance table, and the gallery description.
- Gallery examples `fea_engine/examples/gallery/fea_09_sparse_obstacle_contact.py`, `fea_10_bdf2_contact_dynamics.py` and `rom_engine/examples/gallery/rom_07_contact_rom_dynamics.py`, each with its figure; the gallery READMEs list them. Figures were produced in the sandbox (2 CPUs); not yet run on the author's machine.

### Wave 23 closed (2026-10-16)
Contact modelling and contact ROMs are complete: items 211-216 as listed above and in `fea_engine/docs/consolidated_future_roadmap.md`; item 217 closed as a decision (keep `Quad4MindlinPlate`, no new element). Full suites on the author's machine: `fea_engine` 1553 passed, 12 skipped, 2 xfailed; `rom_engine` 658 passed, 1 skipped, 2 failed (the known operator-inference accuracy failure, and a rounding-sensitive count in `test_domain_partition.py`, whose test now checks where the weak elements can be; that file passes, the full `rom_engine` suite was not re-run). Not done: friction, Newmark, parametric dynamic prediction, a dense-route run at 39,601 DOFs.

### Wave 22 closed (2026-10-15)
Batched nonlinear element kernels (opt-in) are complete: items 198-210 as listed below and in `fea_engine/docs/batched_nonlinear_kernels_plan.md`. Loop versions remain the default. Open at closing: the full pytest run on the author's machine had not been reported; not tested: 10^5-element meshes, batched friction, pair updating during a solve.

### Added (paper experiments, batched kernels)
- `paper/experiments/e10_batched_kernels.py` (+ `run_all.py` entry, README row): one block per element family, 2-D and 3-D contact, hyper-reduction, constraint-elimination overhead and the torch kernels, with the maximum difference reported next to every ratio; writes `paper/results/batched_kernels.json` (environment included). A run on the 2-core sandbox is stored there; rerun on your machine to replace it (the torch block runs only where torch is importable).

### Added (fea_engine, torch backend of the batched kernels)
- `batched_kernels_torch.py`: `tl_internal_force` / `tl_tangent` (total-Lagrangian kernels written once for numpy and torch, 2-D and 3-D), `internal_force_batch_torch` / `tangent_stiffness_batch_torch` (numpy in / numpy out, `device=`), `assemble_internal_force_torch` / `assemble_tangent_stiffness_torch` (structural blocks of Quad4PlaneStressTL, Hex8SolidTL, Hex20SolidTL, Tet10SolidTL; contact, springs, constraints and element state refused). `tests/test_batched_kernels_torch.py` (30 tests): 29 passed, 1 skipped (the torch-absent case), 0 failed on the user's machine, including the CUDA test. No timing.

### Added (fea_engine, linear constraints in nonlinear analysis)
- `constraint_elimination.EliminatedSystem` and `FESystem.eliminate_constraints()`: the linear constraints of `add_constraint` / `tie` are eliminated exactly (`u = T q`, `f_q = T^T f(Tq)`, `K_q = T^T K T`, dense or CSR). `solve_nonlinear_static` and `solve_nonlinear_arc_length` now accept constrained systems automatically (displacements returned in the full numbering); `solve_nonlinear_displacement_control` works on the explicit object. Homogeneous constraints and zero prescribed values only; not the transient driver. `tests/test_constraint_elimination.py` (9 tests); constrained patch test (two halves tied vs one piece, large displacement) agrees to 9e-16.

### Added (fea_engine, batched Tet10SolidTL)
- `Tet10SolidTL.internal_force_batch` / `tangent_stiffness_batch` (the generic total-Lagrangian array kernels with the element's own 4-point rule) and the geometry-cache hook `own_batch_geometry` (the cache takes the element's own `_reference_geometry_batch` instead of `MeshTransformation`'s 8-point rule). `tests/test_tet10_tl_batched.py` (14 tests); timing script `tests/batch_timing_tet10.py` (768 elements: kernel force 20.6x, tangent 33x, system force 30x, CSR tangent 10x faster than the dense tangent assembly, 2 cores).

### Added (fea_engine, batched 3-D contact)
- `contact_batch.ContactSet3D` (node-to-triangle penalty pairs in array form; the law, force split and consistent Gauss-Newton tangent of `NodeToSurfaceContact3D`, or its central-difference tangent on request; optional named smoothing and nearest-candidate selection, both off by default), `candidate_pairs_3d` (KD-tree broad phase) and `closest_point_on_triangles` (array form of the scalar region test, same precedence). `tests/test_contact_set_3d.py` (21 tests); timing script `tests/batch_timing_contact_3d.py` (1152 pairs: contact force 92x, tangent 69x, system CSR tangent 6.4x faster than one element per pair, 2 cores). Note: with the consistent tangent Newton stalls on the test model for k_p >= 700 (also with the per-element registration), through active-set chattering of the plain penalty ramp; `consistent_tangent=False` or `smoothing_length` of 0.005 or more converged in every case tried.

### Added (fea_engine, batched 2-D contact)
- `contact_batch.ContactSet2D` (many node-to-segment penalty pairs in one array evaluation; the law, force split and central-difference tangent of `NodeToSegmentContact2D`; optional named smoothing, off by default), `candidate_pairs_2d` (KD-tree broad phase, same pairs as `find_contact_pairs_2d`) and `FESystem.add_contact_set` (force, dense and CSR tangent). `tests/test_contact_set_2d.py` (19 tests); timing script `tests/batch_timing_contact.py` (80 pairs: contact force 20x and tangent 21x faster than one element per pair, system CSR tangent 4.8x, 2 cores).

### Added (fea_engine and rom_engine, hyper-reduction hooks)
- `FESystem.element_forces(u, mat, elements=None, vectorized=None, chunk_size=None)`, `element_tangents(...)`, the callback forms
  `element_forces_local(elements, U_local, mat)` / `element_tangents_local(...)`, `element_dofs(elements=None)` and `n_elements`:
  per-element internal forces (E, ndof) and tangents (E, ndof, ndof) of a chosen subset, using the batched kernels where a block
  supports them and the per-element loop otherwise. Rows scatter to `assemble_internal_force` / `assemble_tangent_stiffness`
  (no contact or springs). `tests/test_element_response_hooks.py` (9 tests).
- `rom_engine`: `ecsw_training_matrix_batched`, `ECSW.fit_batched` and keyword-only `elem_forces_fn` / `elem_tangents_fn` on `ECSW`,
  `nonlinearity_indicator_batched`: one callback call per snapshot (or per reduced force) instead of one per element. The per-element
  functions are unchanged. `rom_engine/tests/test_hyper_reduction_batched.py` (8 tests); timing script
  `rom_engine/tests/hyper_reduction_timing.py` (measured 92-112x for the training matrix, 74-87x for the indicator on a 400-element
  Quad4PlaneStressTL plate, 2 cores).

### Added (fea_engine, elements)
- `Quad4PlaneStressTL` (element `"quad4_plane_stress_tl"`, `elements/nonlinear_solids.py`): 4-node plane-stress quadrilateral with
  Total-Lagrangian geometric nonlinearity and a St. Venant-Kirchhoff law (`material.D_plane_stress` on the Green-Lagrange strain),
  analytic tangent `B_nl^T D B_nl + G^T S G` (Nikiema et al. 2026, Eq. 18 in 2-D). Full 2x2 integration, no hourglass control.
  `tests/test_quad4_tl.py` (7 tests): tangent against central differences at small and large displacement, symmetry, linear limit,
  zero force under rigid rotation, exact uniform-stretch force, equality with `TrussTL2D` for a nu = 0 strip at 40% stretch, and a
  cantilever through `solve_nonlinear_static`. Known limit: like `Quad4PlaneStress`, it shear-locks in bending on slender meshes
  (80x4 mesh of the BE7 cantilever: linear Q4 tip 3.8 against 33.2 analytic), so beam-theory benchmarks are not valid for it.
  `solve_nonlinear_static` ignores `FESystem(thickness=...)`; pass `thickness=` to the solver call.

### Added (fea_engine, 3-D total-Lagrangian hexahedra)
- `Hex8SolidTL` and `Hex20SolidTL` (`elements/hex_tl.py`; registered as `"hex8_solid_tl"`, `"hex20_solid_tl"`): 8- and 20-node
  hexahedra with Total-Lagrangian geometric nonlinearity and a St. Venant-Kirchhoff law (`mat` = 6x6 `D_solid3d` matrix or the
  `Material`), a per-Gauss-point reference implementation and independently written batched kernels (`internal_force_batch`,
  `tangent_stiffness_batch`) that work with `FESystem(vectorized=True)`, the CSR tangent and `sparse_tangent=True`. `gauss_order`
  constructor argument (defaults 2 and 3). `Hex20SolidTL(gauss_order<3)` warns: the 2x2x2 rule has 6 spurious zero-energy modes
  per isolated element and a single-row mesh keeps them (singular tangent at zero, Newton raises at load step 1; meshes with two
  elements across the width or the thickness had none).
  Measured in the package (2 CPU cores, best of 3): batched against the per-Gauss-point reference loop, kernel force / tangent
  41.6x / 29.3x for 1536 Hex8 elements, 19.3x / 13.3x for 720 Hex20 elements (11,319 DOFs); `FESystem` force 50.0x and 20.2x;
  agreement 2e-16 to 1.7e-14 relative. Locking, 60x12x2 mm strip against Timoshenko: Hex8 0.282, 0.575, 0.804 (meshes 12x2x2,
  24x2x2, 48x2x4), Hex20 2x2x2 0.928 to 0.979, Hex20 3x3x3 0.897 to 0.974. Large-deflection cantilever (P L^2/(E I) = 1, nu = 0)
  against the elastica 0.3017 / 0.0561: Hex20 0.3016 / 0.0564 (3x3x3, 12x1x1) and 0.3020 / 0.0565 (2x2x2, 12x1x2); Hex8 locks
  (0.080 / 0.004). The values agree with the sibling project's to three decimals; the project's "0.1641" for single-row 2x2x2
  Hex20 was an unconverged state (its script prints 0.7518 now), which the package reports as a Newton failure.
  Tests: `test_hex_tl.py` (25), `test_hex_tl_batched.py` (27), `test_hex_tl_validation.py` (26); `tests/batch_timing_hex.py`.
  Use the Newton tolerance 1e-7 for stiff 3-D cantilevers (residual floor about 2e-9). Not done: neo-Hookean or other laws,
  batched path-dependent state.

### Added (fea_engine, sparse tangent and sparse Newton path)
- `FESystem.assemble_tangent_stiffness(..., sparse=True)` returns a `scipy.sparse.csr_matrix` (default `sparse=False` is the
  unchanged dense array). Batched blocks scatter through a per-block CSR pattern and entry-to-data position map built once
  (`batched_kernels.SparsePatternCache`, `build_sparse_pattern`, `scatter_add_csr_data`); loop blocks, contact elements and
  springs are added as COO triplets. The pattern survives mesh motion and is rebuilt if the element-to-DOF map changes.
- `sparse_tangent=False` and `lu_ordering=None` keywords on `solve_nonlinear_static`, `solve_nonlinear_displacement_control`,
  `solve_nonlinear_arc_length` and `solve_nonlinear_transient` (CSR free block, SuperLU; arc length factors once per iteration
  for its two right-hand sides; not available with `backend="torch"`); `reuse_factorization=False` on `solve_nonlinear_static`
  (modified Newton: tangent factored once per attempt, dropped when an iteration fails to reduce the residual). Matching
  `NewtonOptions` fields `sparse_tangent`, `lu_ordering` (NATURAL, MMD_ATA, MMD_AT_PLUS_A, COLAMD, symmetric) and
  `reuse_factorization`. Defaults reproduce the previous dense calls exactly.
  Measured (2 CPU cores, Quad4PlaneStressTL plates, best of 2-3): 3362 DOFs, dense solve 609 ms against sparse LU 17.9 ms
  (34x); 10,082 DOFs, 14.0 s against 124 ms (113x); CSR tangent assembly 15.4 ms against 31.7 ms for the batched dense one
  at 3362 DOFs. End-to-end `solve_nonlinear_static` (3 load steps, mildly nonlinear, tol 1e-8) on a 20x20 plate:
  2.86 s loop, 0.25 s batched dense, 0.06 s batched sparse; 40x40 plate: 5.23 s batched dense, 0.25 s batched sparse;
  results agree to 1e-14 relative. A 100x100 plate (20,402 DOFs; the dense tangent alone would need 3.3 GB) assembles and
  solves in 0.18 s + 0.26 s with a 51 MB peak (tracemalloc). `tests/test_sparse_newton.py` (22 tests). The symmetric-mode LU
  ordering is a measured opt-in: it gave no gain on a generic Hex20 box mesh in the planning study.

### Added (fea_engine, batched Quad4PlaneStressTL and vectorized assembly)
- `Quad4PlaneStressTL.internal_force_batch` / `tangent_stiffness_batch` (any Gauss order, thickness; Gauss-point sum folded into
  one matrix product) and `FESystem.assemble_internal_force` / `assemble_tangent_stiffness` with new keyword arguments
  `vectorized=None` and `chunk_size=None`, plus the attribute `FESystem.batched` (default False) and
  `FESystem.last_assembly_modes` ("batched" or "loop (reason)" per block). Blocks without batch kernels, with path-dependent
  state, contact elements and springs stay on the per-element loop. `batched_kernels.scatter_add_matrix`. Default behaviour is
  unchanged: with no new argument the loop runs and the result type is the same dense array. Batched and loop results agree to
  about 1e-15 relative (tests require 1e-12). Measured on 2 CPU cores, 324 elements / 722 DOFs, best of 5: internal force 118.9 ms
  (loop) against 1.09 ms (batched), 109x; dense tangent 150.0 against 7.87 ms, 19x (includes the dense scatter); 1600 elements /
  3362 DOFs, best of 3: 135x and 24x. One machine, so orders of magnitude, not exact ratios.
  `tests/test_quad4_tl_batched.py` (26 tests), including the golden loop Newton path reproduced to 1e-9.

### Added (fea_engine, batched-kernel foundation; no behaviour change)
- `batched_kernels.py`: the opt-in batch-method protocol (`supports_batch`, `internal_force_batch`, `tangent_stiffness_batch`),
  memory-bounded chunking (`chunk_slices`, `map_chunks`, byte estimates), a vectorised element-DOF map and bincount scatter, and
  `BlockGeometryCache` (reference shape gradients and JxW from `MeshTransformation`, rebuilt when nodes, connectivity or Gauss
  order change). `FESystem.block_geometry`, `clear_block_geometry` and `batch_support_report`; `Element.supports_batch = False`.
  No element implements the batch methods yet and no assembly path calls them, so existing results are unchanged.
  Tests: `tests/test_batched_kernels_foundation.py` (18), `tests/test_golden_loop_baselines.py` (10, frozen loop results for
  `Quad4PlaneStressTL` and `Tet10SolidTL`), helpers `tests/batch_conformance.py` and `tests/batch_timing.py`.
  Plan: `fea_engine/docs/batched_nonlinear_kernels_plan.md`.

### Added (fea_engine, visualization)
- `visualization/pyvista_plot.py` (optional `pip install fea_engine[viz]`, PyVista): `to_pyvista` (Mesh / MultiBlockMesh to
  `pyvista.UnstructuredGrid`, nine cell types), `displacement_vectors`, `add_displacement`, `deformed_grid`, `plot_field`
  (nodal/element field contours, optionally on the deformed mesh), `plot_deformed`, `save_vtk`, `set_off_screen`.
  `tests/test_pyvista_plot.py` (31 tests; 28 run without a display) checks the VTK node order of the quadratic cells.
  Example `examples/gallery/fea_07_pyvista_visualization.py`.
- `visualization/pyvista_animation.py` (`animate_history`, `animate_mode`, `mode_history`: GIF/MP4, colour limits and scale fixed
  over all frames), `visualization/pyvista_sections.py` (`slice_field`, `clip_field`, `threshold_field`, `plot_slice`,
  `plot_clipped`, `plot_threshold`), `visualization/pyvista_comparison.py` (`compare_fields`, `field_error`: full-order, reduced-order
  and error panels with relative L2 / max metrics). `plot_field` and the other plot functions accept a callable `field(U)`.
  Tests `test_pyvista_animation.py`, `test_pyvista_sections.py`, `test_pyvista_comparison.py` (64 PyVista tests in all; 53 run without a
  display); the display fixture lives in `tests/conftest.py`. Example `examples/gallery/fea_08_pyvista_animation_sections_rom.py`.

### Added (fea_engine, contact)
- `contact_solvers.py`: exact multi-node Signorini contact on plain arrays. LCP solvers (`lcp_active_set`, `lcp_lemke`,
  `lcp_projected_gauss_seidel`, `solve_lcp`), `solve_contact_static`, `solve_contact_dynamics` (implicit two-step scheme)
  and `solve_contact_newton` (sequential linearisation). Frictionless, constant gap map. (`solve_contact_static_sparse`, the sparse
  route, is listed under Unreleased.)
- `mortar.py`: `dual_mortar_operator` and `MortarTie2D` (tied and unilateral dual-mortar coupling of non-matching meshes,
  straight 2-D interfaces, linear segments, small displacements).
- `NodeToSurfaceContact3D` (element `"node_to_surface_contact_3d"`), `closest_point_on_triangle_3d`, `find_contact_pairs_3d`.

### Added (rom_engine, contact)
- `complementarity.py` (dense LCP copy, `solve_reduced_contact`), `contact_dual_basis.py` (NMF dual basis, `ContactROM`,
  rank/inf-sup report), `contact_greedy.py` (contact-condition greedy indicator), `contact_hyper_reduction.py`
  (contact-aware ECSW, constraint-element completion, NNLS force reconstruction, basis enrichment, reduced contact Newton),
  `domain_partition.py` (static condensation of the linear zone plus an element nonlinearity indicator designed here,
  since the source paper withholds its own), `contact_validation.py` (max-normalised error metrics).
- `friction_contact_models.py`: `JenkinsContact` (macro-slip stick/slip/lift-off elements for harmonic balance, exact
  Jacobian). `forced_response_hbm.py`: `ForcedHBM`, pseudo-arclength `forced_response_continuation`, `equivalent_resonance`,
  `equivalent_properties_vs_force`.
- `interface_reduction.py`: dual Craig-Bampton and its assembly, joint interface modes, Gram-Schmidt interface modes,
  Fourier and multi-stage Fourier interface bases, trial vector derivatives, frequency/MAC metrics.
- `component_pod.py` (component POD with mortar coupling), `operator_inference.py` (Craig-Bampton-structured SPD
  operator inference with LCP contact dynamics), `hyper_reduced_hbm.py` (harmonic ECSW and the residual error
  indicator of Morsy, Kast and Tiso 2022), `rubin_dual_basis.py` (Rubin plus dual modes, `reidentify_polynomial_force`),
  `contact_comparison.py` (comparison harness) and `examples/contact_rom_comparison.py`.
- `torch_contact_bases.py` (opt-in, not exported). Its 5 tests (`tests/test_torch_contact_bases.py`) pass against the NumPy
  originals on the maintainer's PyTorch machine (2026-10-13; 16 of 16 together with `test_torch_system_bases.py`).

### Added (rom_engine)
- System-driven bases for geometrically nonlinear structures (`modal_derivatives.py`): `static_modal_derivatives`
  and `dynamic_modal_derivatives` from a tangent-stiffness callable (central differences, one LU factorisation),
  `modal_interaction_weights` / `select_modal_derivatives` (maximum modal interaction) and
  `augment_with_derivatives` (M-orthonormal augmented basis).
- `dual_modes`: membrane enrichment from nonlinear static solves of the full model. The ranking rule is
  reconstructed from a partly garbled source equation; the docstring says so.
- `enhanced_enforced_displacement_rom` / `EnhancedEnforcedDisplacementROM` (`nonlinear_rom.py`): polynomial reduced
  force identified from reduced tangent probes only; pair probes (O(m^2) evaluations) already identify every term.
- `quadratic_manifold.py`: `QuadraticManifold` (`u = Phi q + 1/2 Omega(q,q)`, configuration-dependent reduced
  mass, convective force), `fit_quadratic_manifold`, `manifold_from_derivatives`, `lifted_training_states`,
  `ManifoldECSW` (hyper-reduction trained without full-order simulation) and `QuadraticManifoldROM`.
- `SlowFastROM` (`slow_fast.py`), `nnm_backbone_in_subspace` (`subspace_nnm.py`), `mode_sensitivities` /
  `updated_modes` (`parametric_modes.py`).
- `cms.py`: `free_interface_cms` (Rubin, MacNeal; requires a non-singular K) and `reduce_interface`
  (characteristic constraint modes).
- `validation.py`: `compare_bases`, `effective_speedup`, `break_even_queries`.
- `torch_system_bases.py`: opt-in PyTorch counterparts (`torch_*`) of the above, side by side with the NumPy
  versions; not exported from the package. Tests: `tests/test_torch_system_bases.py` (skip without torch).
- Measured on a 20-element clamped-clamped geometrically nonlinear beam loaded along mode 1 to three thicknesses
  of deflection (relative error against the full nonlinear solve): 3 modes alone 6.8%; with modal derivatives
  (9 vectors) 0.57%; dual modes 1.3%; quadratic manifold (still 3 coordinates) 0.57%. Tests: `test_modal_derivatives`, `test_dual_modes_eed`, `test_quadratic_manifold`,
  `test_slow_fast`, `test_subspace_nnm`, `test_free_interface_cms`, `test_parametric_compare`.

- `enhanced_enforced_displacement_rom(..., mode_scales=)`: per-coordinate probe sizes (array or callable of the
  amplitude). Needed for modal-derivative coordinates, which grow like the square of a mode amplitude; probing them
  at the mode amplitude gave a 91% static error in our beam test.
- `examples/system_driven_bases_timing.py` now also runs transient releases and a clamped corotational plate
  (`tests/shell_plate_fixtures.py`), resumable with `--cache`. Measured: manifold + ECSW 9.0x on a 100-element beam
  transient and 4.0x / 10.0x on 4x4 / 6x6 plate transients; Galerkin 1.0x to 1.6x; polynomial force fastest per run
  but 124 s to 274 s offline and failed on the beam transient. 6x6 plate accuracy (7.5% for every model) is unexplained.
- `examples/system_driven_bases_timing.py` and measured timings (2 CPU cores, best of 3) against a full-order
  load-stepped Newton solve over a sweep of 8 loads: quadratic manifold with ECSW 3.0x, 10.9x and 57x faster per
  query on 20, 100 and 400 beam elements (errors 0.81%, 0.83%, 4.1%), breaking even after 1 to 2 queries;
  Galerkin on a reduced basis only 3x to 5x because it still evaluates the full-order force; the polynomial
  (EED) force 168x faster per query at 400 elements but with 18.7 s offline, 13.7% error and a failed Newton
  solve on the 100-element mesh. See the user guide for the full table.

### Changed (renames)
- Renamed modules and tests that carried wave or phase numbers: `rom_engine.wave13_validation` is now
  `rom_engine.cross_configuration_validation` (no alias kept; update imports); tests
  `test_wave13_validation`, `test_wave1_newton_robustness`, `test_shell4director_phase2/3` and the script
  `validate_phase_b_coupling.py` and doc `phase4_error_bounds_greedy_roadmap.md` now have descriptive names.

### Added (fea_engine)
- Batched stress recovery: `stress`, `strain` and `von_mises` evaluate each block with array operations
  (`vectorized=True`, default). Measured speed-up over the per-element loop (best of repeats, 2-core CPU,
  `paper/experiments/e2_recovery_speedup.py`): about 25x to 55x on Quad4 meshes of 100 to 3600 elements and
  about 35x to 45x on Hex8 meshes of 216 to 2744 elements (run-to-run variation a few percent); 10,000 Quad4
  elements take about 45 ms. `vectorized=False` keeps the old loop, which is also used
  automatically for blocks with position-dependent coefficients. Results agree to rounding.
- Optional torch paths (torch is not required): `stress/strain/von_mises(..., backend="torch", device=)`,
  differentiable `FESystem.stress_tensor(U)` / `von_mises_tensor(U)` that return torch tensors backpropagating to
  `U`, `ReducedSystem.solve(backend="torch", device=, method="auto"|"dense"|"cg")` (works with constraints) and
  `ReducedSystem.to_torch()`. `expand/recover/restrict/residual` accept torch tensors. Computation is float64.
  Tests: `tests/test_torch_recovery_and_linear_system.py` (torch cases skip when torch is not installed).
- `FESystem.form_linear_system(F=None, K=None)` returns a `ReducedSystem`: the constrained `K`, `F` (prescribed
  values already moved to the right-hand side), `restrict`, `expand`, `recover` (full `FEField`),
  `reduce_matrix(M)`, `solve()` and `residual()`. Use it to bring your own solver, preconditioner or ROM.
- `fea_engine.export.write_vtu` and `write_series`: ParaView/VisIt output (`.vtu`, `.pvd` time series) of meshes
  and `FEField` / `FieldSeries` results (vectors, rotations, mode shapes, complex fields, extra point and
  cell data; ASCII or base64 binary). NumPy only.

- Derived results as `FEField`s: `FESystem.stress`, `strain`, `von_mises` and `reactions`. Stress is computed
  at the integration points with the assembled `D` (coefficients included) and projected to the nodes;
  `at="elements"` gives element averages. Supported: Quad4/Quad8/Tri3/Tri6 plane stress and
  Hex8/Hex20/Tet4/Tet10 solids. `reactions` returns `K U - F` at constrained DOFs, with force and moment units.
- `fea_engine.coefficients`: material, density and thickness that vary in space. `by_position(fn, at=)`,
  `by_element(values)` and `from_material(fn, builder, at=)` are accepted by `assemble_stiffness`,
  `assemble_mass` and `assemble_lumped_mass`. `at="centroid"` (default, any element) is piecewise constant;
  `at="gauss"` evaluates at integration points for the supported plane-stress and solid elements.
  A constant coefficient reproduces the plain assembly. Linear assembly only; not with `vectorized=True`.
- `FEField` accepts per-DOF unit labels (`dof_units`), so stress fields report `Pa` and moments `N*m`.

- Springs, foundations and constraints (`fea_engine.boundary`): `add_spring` (grounded springs, optional
  support displacement), `add_elastic_foundation` (Winkler / Robin term `k (u - u_ref)` on boundary edges or
  faces, `k` constant or a function of position), `add_constraint` (general `sum c_i u_i = value`) and `tie`
  (equal-DOF ties between node sets, with an offset for periodic boundaries). Springs and foundations live in
  `K`, survive re-assembly and work in the nonlinear drivers. Constraints are eliminated exactly (the reduced
  matrix stays symmetric positive definite); `solve_static`, `solve_modal` and `form_linear_system` honour
  them, every other solver raises `NotImplementedError` instead of ignoring them.
- `fea_engine.convergence` (`run_study`, `observed_order`, `pairwise_orders`, `richardson`) for mesh-convergence
  studies, and an independent benchmark suite (`tests/test_benchmarks_convergence.py`): patch tests on all eight
  continuum elements, exact pure-bending reproduction by Quad8/Tri6, observed convergence orders for Quad4, Tri3,
  Euler-Bernoulli and Reissner beams and axial-bar vibration, and the large-deflection cantilever elastica checked
  against a SciPy quadrature.

### Changed (fea_engine)
- `FEField.magnitude()` raises a clear `ValueError` for a field with no translational components
  (previously it returned zeros); `FEField.plot()` of a scalar field draws its single component.
- The vtk export writes one-DOF fields as scalars.

## fea_engine 1.0.1

### Changed (behaviour you may notice)
- **Re-assembly replaces instead of accumulating.** Calling `assemble_stiffness`, `assemble_mass` or
  `assemble_lumped_mass` a second time used to silently add to the existing matrix (doubling it). It now replaces
  the matrix and emits a one-time `UserWarning`. Pass `accumulate=True` to add on purpose. A failed re-assembly
  restores the previous matrix.
- **Invalid input now fails loudly.** `fix_dofs`, `add_nodal_force`, `add_consistent_edge_load` and
  `add_consistent_facet_load` raise `ValueError` for an empty node selection, a node id outside the mesh, or a
  local DOF outside `0..dofs_per_node-1`. A rejected call leaves no partial constraints.
- **Solve guards.** `solve_static` raises `RuntimeError` if the stiffness was never assembled and warns when the
  load vector is all zeros with nothing prescribed. `solve_modal`, the transient solvers and `solve_harmonic`
  raise `RuntimeError` (previously `assert`) when `M` is missing.
- **Scalar density.** A scalar `rho` given to a plane or solid element raises a `ValueError` that says to pass
  `rho * np.eye(n)`.
- **Result type.** `solve_static`, `solve_modal` (mode shapes) and `solve_harmonic` return `FEField`, an
  `ndarray` subclass. Indexing, arithmetic, reductions and saving behave as before.

### Added
- Named DOFs on every element (`dof_names`, aliases) accepted by `fix_dofs` and the load methods;
  `FESystem.dof_names`, `FESystem.dof_index`.
- Named node sets: `Mesh.add_node_set`, `node_set`, `select_nodes(x=, y=, z=, name=)`, usable wherever node ids are.
- `FEField` with `.component`, `.nodal`, `.at`, `.magnitude`, `.to_dataframe`, `.plot`, `.unit_of`; `FESystem.field`.
- `FieldSeries` for load paths, time histories and modes; `FESystem.series`, `FESystem.modal_series`.
- `NewtonOptions`: shared `tol`, `max_iter`, `du_tol`, `energy_tol`, `line_search`, `verbose`; every nonlinear and
  contact driver accepts `options=`. Explicit keywords win.
- `fea_engine.batch.map` for parameter sweeps (serial, thread or process pools, ordered results, error collection).
- `fea_engine.units`: unit labels (`SI`, `MM_N_TONNE`, `UnitSystem`), `Material.units`, `FESystem.units`.
  Labels only; nothing is converted.
- MIT `LICENSE` in each package, author and SPDX headers in every module.

### Fixed
- Invalid-escape `DeprecationWarning` in `tests/test_nonlinear_cantilever.py`; the intended zero-load warning in
  `tests/test_adaptivity.py` is filtered.

## rom_engine 0.2.0

### Added
- `cms` (Craig-Bampton, Guyan, substructure assembly), `hyper_reduction` (ECSW, DEIM/QDEIM, gappy POD, hooked into
  `IntrusiveNonlinearROM`), `linear_dynamics` (reduced Newmark, modal superposition), `validation` (`validate_rom`).
- MIT `LICENSE`, author and SPDX headers in every module.

### Fixed
- Balanced truncation, Hankel-norm and frequency-weighted truncation were sensitive to the BLAS/LAPACK build
  (4 test failures with Intel MKL). The state-space system is now equilibrated with power-of-two diagonal scaling
  (LAPACK `?GEBAL`) before the Gramians are computed.

## Earlier versions
`fea_engine` 1.0.0 and `rom_engine` 0.1.0 were the first tagged states of the packages.
