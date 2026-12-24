# Epoxy validation: viscoelastic and viscoplastic models against tests

| Data | Result |
|---|---|
| SR 1500 epoxy, up to 2% strain (below) | viscoplastic model predicts seven tests within 1 to 5% |
| **LY556 epoxy and T700/LY556 ply ([second part](#ly556-epoxy-and-ply))** | ply stiffness and slow pull predicted; **creep at 50 °C and damping in cyclic shear are far off** |

## SR 1500 epoxy

Compares `fea_engine.viscoelasticity` and `fea_engine.viscoplasticity` with room-temperature tension tests on SR 1500 / SD 2503 epoxy
(Guedes & Morais 2025, Materials 18:404, open access).

```
python run_validation.py          # about 15 seconds
python run_validation.py --fit    # calibrates again first, about 6 minutes
```

![Epoxy: models against rebuilt test data](epoxy_validation.png)

**How the measured curves were obtained.** The paper shows them only as figures. It also lists the parameters of four models fitted by its authors and the error of each model for each test. The curves here are
rebuilt from the model with the smallest error for that test, so they carry that error (last column). They are not the raw measurements.

**Calibration** used three tests, the same ones as in the paper: creep at 6 and 24 MPa for 300 s, and the fastest pull. The rest is prediction.

| Test | | Linear viscoelastic, rms error | Viscoplastic, rms error | Uncertainty of the rebuilt data |
|---|---|---|---|---|
| Creep at 6 MPa, 300 s | fitted | 7.1% | 1.6% | 0.4% |
| Creep at 24 MPa, 300 s | fitted | 4.4% | 1.8% | 0.4% |
| Pull at 0.01 per s to 2% strain | fitted | 6.3% | 1.5% | 1.3% |
| Pull at 0.001 per s | predicted | 6.6% | **1.5%** | 1.7% |
| Pull at 0.0001 per s | predicted | 7.6% | **2.0%** | 5.6% |
| Creep at 6 MPa, 24 hours | predicted | 4.1% | **5.3%** | 3.9% |
| Relaxation at 0.25% strain | predicted | 3.8% | **1.9%** | 0.4% |
| Relaxation at 0.5% strain | predicted | 1.9% | **1.0%** | 1.5% |
| Relaxation at 1% strain | predicted | 4.0% | **1.7%** | 1.4% |
| Creep in steps 6-12-24-30 MPa | predicted | 3.7% | **3.3%** | 3.2% |

- **Linear viscoelasticity** has only two fitted numbers here. It cannot follow the curved stress-strain line and is 13% too stiff at 2% strain. It is adequate up to about 1% strain.
- **The viscoplastic model** has seven fitted numbers. It predicts the slower pulls and the relaxation well. It creeps too little over long times: 8% low after 24 hours, because its calibration covers only 300 s.
- **Not tested:** unloading and recovery. The paper has such tests, but the model that fits them best is not described fully enough to rebuild the curves. In general, polymers recover most of this strain, and a model with
  permanent plastic flow may keep too much of it.
- **Also not covered:** compression, multiaxial stress, other temperatures, strains above 2%, failure.
- **Same material only.** The parameters are for this epoxy, not for LY556. Poisson's ratio (0.35) is assumed; it does not affect these tests.

`published_models.py` contains the models from the paper (CC BY 4.0).

## LY556 epoxy and ply

```
python ly556_validation.py        # about 30 seconds
```

![LY556 epoxy and T700/LY556 ply](ly556_validation.png)

Data: Koch et al. (2019) Materials 12:1727, open access. Curves were read from the figures (about +-1 MPa). Both models were fitted to the two faster pulls of the pure epoxy only (the linear one up to 1.6% strain). Everything
else is prediction. Fibre data are nominal values for a standard carbon fibre, not measured on T700.

| Predicted | Viscoplastic | Linear viscoelastic | Test |
|---|---|---|---|
| Slowest pull (120 % per hour), rms error up to 4% strain | **3.3%** | 15% (useless above 2% strain) | |
| Creep strain at 43 MPa, 50 °C, 1000 s | 1.54% | 1.88% | 2.14 to 2.64% |
| Creep strain, 3500 s | 1.55% | 1.95% | 2.30 to 2.80% |
| Ply in cyclic shear, slope of the loop | 3.63 GPa | 3.78 GPa | 3.33 GPa |
| Ply in cyclic shear, energy lost per cycle (loop area) | 0.17 | 0.48 | 2.37 MPa% |

| Ply stiffness from the unit cell (61% fibres) | Predicted | Measured |
|---|---|---|
| E1 | 141 GPa | 129 +- 5 |
| E2 | 7.97 GPa | 8.05 +- 0.44 |
| G12 | 3.65 GPa | 3.91 +- 0.19 |
| nu12 | 0.277 | 0.317 +- 0.008 |

- **What works:** the ply stiffness across the fibres and in shear follows from the epoxy within 7%, and the epoxy's stress-strain curve at another speed within 3.3%.
- **What fails:** creep at high stress and temperature is too small, by 28 to 45% (viscoplastic) and 12 to 30% (linear viscoelastic), and the energy lost per cycle is 5 to 14 times too small. **Do not use these models for creep of LY556 at high stress or for damping.**
- **Likely reasons.** Pulls at three speeds differ by only a few per cent, so they say little about creep. Real epoxy also relaxes faster at high stress; the authors of the data describe it with relaxation times that depend on the
  stress, which neither model here has.
- **Unknowns on the test side.** The frequency of the shear loop is not given (6 Hz assumed, as in the fatigue tests of the paper), and a phase lag in the strain measurement would widen the loop. The loading time in the
  creep test was estimated from the figure (200 s). Neither is likely to explain errors of this size.
