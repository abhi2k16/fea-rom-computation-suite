# Bundled 48 × 48 panel inputs

These files are a local snapshot of the clamped cylindrical panel study for
the R1–R16 releases. The scripts resolve them relative to
[`cubature_panel_model.py`](../../cubature_panel_model.py), regardless of
the working directory. See the [benchmark instructions](../../cubature_online.md).

- `basis.npz` contains exact numeric copies of the 40 columns of `basis` from
  the Arm B model and the first 16 columns of `ranked` from the enrichment
  candidates. The other candidate sets and fitted coefficients are unused.
- `preflight.json` records the energy scale and release definitions.
- `startstates.npz` and `startstates.json` contain the shared initial states
  and their metadata. The loader checks the recorded SHA-256 hash.
- `reference/ref_R*_k4.npz` contains the 16 reference histories. The benchmark
  uses the second strain column on the 1,281-sample grid over 20 ms.
- `baseline/pred_ranked16_R*.json` contains the original full-integration
  condensed cubic comparison scores.

The local model keeps the geometry, assembly, static condensation and
basis construction used in the study and uses the suite's Quad4Marguerre
element. Generated operator caches stay separate from these inputs.
