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

## Measured on 15 December 2026

Windows, Intel i7-9750H, Python 3.10, NumPy 1.26.4 and SciPy 1.15.3,
single-threaded MKL. Other jobs ran during the study. Use the alternating
short-window timings below to compare methods under more similar loads.

### Complete 20 ms releases

| Rule | Passed ≤1% | Median error | Worst error | Held-out force error | Batch solve (s) | Method arrays (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Direct 449 | 12/16 | 0.822% | 1.250% (R9) | 0.323% | 121.4 | 17.37 |
| Direct 673 | 16/16 | 0.411% | 0.880% (R14) | 0.213% | 212.9 | 26.04 |
| Direct 785 | 16/16 | 0.195% | 0.849% (R14) | 0.151% | 318.1 | 30.37 |
| Direct 897 | 16/16 | 0.220% | 0.839% (R14) | 0.101% | 355.0 | 34.70 |
| Cubic from 897 | 16/16 | 0.220% | 0.839% (R14) | 0.101% | 1,075.3 | 13.86 |

Both 897 implementations took 28,262 evaluations. Their scores agreed to
within 1e-12 percentage points. The absolute timings above are individual
runs with changing machine load. In particular, the ratio 1,075/355 overstates
the advantage seen in the alternating comparison. R14 alone took 155.3 s
directly and 98.0 s with the cubic, with 18,560 evaluations each.

The 449-point misses were R6, R9, R10 and R14. The 673-point rule is the
smallest tested passing rule. The 785-point rule cuts its median error by
more than half. Error need not decrease monotonically with budget because
the truncated subspaces and sampling locations both change.

The 9,216-point operator occupied 356.55 MiB. Its online force matched the
original condensed force on 20 held-out states to 2.42e-13 relative. The
three-way timing run covered the first 0.5 ms of all 16 releases (698 calls
each). Full evaluation took 141.1 s, direct 897 took 11.2 s and the cubic
took 14.9 s. For the unsampled baseline over 20 ms, the per-release table
uses the study's existing exact condensed cubic scores. No full 20 ms
timing is inferred from this prefix.

### Offline work and break-even

The shared basis and geometry took 14.10 s. Training and selection took
67.76 s, including 13.28 s in selection. The sampled stress coefficients
and patch map took 50.57 s. Converting the 897-point rule to a cubic cost
another 2.26 s. Building all point stress maps in a separate preallocated
array took 41.57 s. Both builds use the same number of static condensation
solves. Their different allocations, patch recovery and background workloads
limit comparisons of the setup times. Cache I/O and verification are excluded.

For repeated single releases, the cubic's 2.26 s incremental cost is recovered
during the first R14 run (57.2 s saved). For a 16-release batch the direct
897-point method cost less to prepare and run in this implementation. Compared
with all points, the roughly 77 s extra setup was recovered within the first
0.5 ms batch (about 130 s saved). These break-even estimates depend on
hardware, batching and the chosen representation.

