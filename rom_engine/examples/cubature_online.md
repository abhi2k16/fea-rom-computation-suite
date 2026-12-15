# Timing a condensed panel ROM

This benchmark compares three ways of evaluating the restoring force of the
same 56-coordinate Marguerre panel. All retain the exact linear stiffness,
including the linear contribution of static in-plane condensation.

- **Full** evaluates the nonlinear transverse force at all 9,216 Gauss points.
- **Direct** evaluates it at the selected points using positive cubature weights.
- **Cubic** contracts the 897-point rule offline into a cubic polynomial.

In-plane displacements are quadratic in the transverse coordinates. The two
point methods precompute the three stress components' quadratic coefficients
by polarization. At runtime they evaluate stress and project the nonlinear
force at every retained point. There is no full-mesh solve during a force call.
The storage trade-off comes from 1,596 unique quadratic products per stress
component per point. The cubic instead uses 56 rows of 32,452 quadratic
and cubic coefficients. It computes those monomials for each state at runtime.

## Reproduce

From the suite root, with both packages installed and the sibling project's
ranked16 basis data, R1–R16 start states and k=4 references available,
run the following in PowerShell. Use a fresh cache directory when changing
the mesh, basis, training sample, seed or reference files.

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$ex = 'rom_engine/examples'
$panel = '../proposed-research/static-inertia-trajectory-allocation/panel-problem'
$cache = '.regress_tmp/cubature_online'
$out = 'rom_engine/docs'
python "$ex/cubature_release_panel.py" $panel "$out/cubature_setup.json" --prepare $cache
python "$ex/cubature_budgets.py" $cache "$out/cubature_setup.json" $panel 449 673 785

foreach ($method in 'full','direct','cubic') {
    python "$ex/cubature_online.py" $cache "$out/cubature_${method}_short.json" $method --steps 32
}
foreach ($method in 'direct','cubic') {
    python "$ex/cubature_online.py" $cache "$out/cubature_${method}_online.json" $method
    python "$ex/cubature_online.py" $cache "$out/cubature_${method}_R14.json" $method --cases 14
}
foreach ($points in 449,673,785) {
    python "$ex/cubature_online.py" "$cache/$points" "$out/cubature_${points}_online.json" direct
}
python "$ex/cubature_compare.py" $cache "$out/cubature_paired.json" --budgets 449 673 785
```

The first step verifies densities against direct condensation and checks
polynomial reconstruction on held-out inputs. Subsequent budget selection
reconstructs the original training matrix from the cached stress map and
checks the 897-point rule before fitting the smaller rules. Smaller rules
are independently fitted at their respective ranks, not prefixes of one rule.

The online driver validates the force before timing. The reported operator
sizes are the bytes of the method-specific numerical arrays excluding common
mass, stiffness, output maps, index arrays and temporary workspace. The
integration timer covers the DOP853 solve, including the energy guard and
dense output. A second timer includes patch recovery and scoring. Loading
the cache and building the operator are excluded from both timers.

Accuracy uses 1,281 samples over 20 ms and the RMS patch strain error divided
by each release's peak absolute FE reference strain. The 56-coordinate basis
was explored on R1–R16 previously. These results are retrospective. A short
timing window cannot establish accuracy over the entire release.

