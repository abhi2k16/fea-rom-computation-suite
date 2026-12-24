# Delamination validation

Predicts DCB, ENF and lever-loaded MMB tests with the sharp-interface phase-field model (`fea_engine.phase_field_specimens`) and compares them with two
published data sets.

```
python run_validation.py peek             # AS4/PEEK, about 15 minutes on 4 cores, no data files needed; finished cases are kept in cache/
python run_validation.py carbon           # carbon/epoxy fabric, about 10 minutes
python run_validation.py carbon --quick   # coarser mesh, about 3 minutes
```

`materials.py` holds the published inputs. The raw carbon/epoxy curves are not in the repository; `data/README.md` says where to get them.

## AS4/PEEK (unidirectional)

![AS4/PEEK](as4_peek_validation.png)

Error in peak load. All inputs are published values and nothing is fitted: elastic constants, toughness and strengths from the 2002 report, bending stiffness E11 = 128.9 GPa and
lever weight (8.23 N) from the report of the laboratory that ran the tests (Reeder 1992).

| Test | Measured peak (N) | **Linear softening, B-K law** | Linear softening, linear mixing | Default long-tail law (`p = 1.5`), linear mixing | NASA cohesive model (2002) |
|---|---|---|---|---|---|
| DCB | 147.1 | **-3.7%** | -3.7% | -8.4% | +4.2% |
| MMB 20% | 108.1 | **-4.6%** | -2.0% | -5.9% | -19.6% |
| MMB 50% | 275.4 | **-0.7%** | +4.0% | -1.3% | -14.1% |
| MMB 80% | 518.7 | **-5.5%** | -3.5% | -10.7% | -7.5% |
| ENF | 734.0 | **-0.9%** | -0.9% | -10.4% | -5.2% |
| Mean absolute error | | **3.1%** | 2.8% | 7.3% | 10.1% |

**Against NASA's own prediction.** With the inputs and laws of the 2002 report (its longer lever, no lever weight, E11 = 122.7 GPa, linear softening, B-K) the two models should agree:

| | DCB | MMB 20% | MMB 50% | MMB 80% | ENF |
|---|---|---|---|---|---|
| NASA (N) | 153.3 | 87.0 | 236.6 | 479.9 | 695.9 |
| This model (N) | 138.4 | 91.2 | 253.5 | 465.6 | 720.3 |
| Difference | -9.7% | +4.9% | +7.1% | -3.0% | +3.5% |

They agree to 5.6% on average. With these inputs this model misses the tests by 8.3% on average, so most of its better result above comes from the better inputs, not from the model.
Corrected beam theory gives 138.5 N for this DCB, close to this model.

- **Why linear softening?** It is the law of the 2002 report, whose strengths (80 and 100 MPa) were used with it. Its importance was noticed only after a first comparison with `p = 1.5`,
  so this is a like-for-like choice, but not a blind prediction.
- **Mesh.** These runs use 12 elements per `ell`; going to 16 changes the peaks by up to 0.3%. An earlier version used 5, which gave peaks up to 4% too high with linear softening and up
  to 2% with `p = 1.5`. The mean error of 2.4% once quoted here for `p = 1.1` came partly from that coarse mesh and is withdrawn.
- One specimen per mode ratio is reported, so the scatter is unknown.

## HTS45/LY556 carbon/epoxy fabric

![Carbon/epoxy](carbon_epoxy_validation.png)

The toughness of this material roughly doubles as the crack grows. A rising mode I toughness was fitted to the DCB crack-growth data only (129 to 297 J/m2 over
8.8 mm); ENF and MMB were not used in the fit. The DCB says nothing about mode II, so two assumptions were fixed beforehand: G_IIc constant, or rising in proportion.

| Test | Measured peaks (N) | Constant onset toughness | Rising mode I | Rising mode I and II |
|---|---|---|---|---|
| DCB (3 specimens) | 34-36 | 28 (-20%) | 32 (-9%) | same as rising mode I |
| ENF (5) | 374-465 | 352 (-15%) | same as constant | 422 (+2%) |
| MMB (4) | 136-172 | 102 (-34%) | 106 (-31%) | 110 (-28%) |

Measured load divided by model load at the same crack length: DCB 1.25 (constant) and 0.97 (rising); MMB 1.29, 1.16 and 1.11. Errors are relative to the mean measured peak.

- The DCB is the fitted test, so its agreement shows consistency, not prediction.
- The ENF peak agrees only under the assumption that mode II toughness rises like mode I. The data do not test that assumption: the real cracks jumped to the load point.
- The MMB peaks remain far too low. The specimens kept loading with little crack growth and then failed in one jump. The model has a smooth toughness and no stick-slip mechanism.
- The paper does not give the span and the MMB lever. 50 mm and 43.7 mm were inferred from the measured stiffness, loads and reported toughness.
- These runs use the default law (`p = 1.5`) and 5 elements per `ell`. With 12 elements the constant-toughness peaks are 1 to 2.5% lower, which does not change the conclusions.
- The model is 5 to 25% stiffer than the tests. Test-rig compliance is a likely reason, but it was not reported.

## Sources

- P. P. Camanho, C. G. Davila, NASA/TM-2002-211737 (2002).
- J. R. Reeder, NASA TM 104210 (1992): stiffness, lever weight, test procedure.
- T. Bru et al., Data in Brief 6 (2016) 680-695, CC BY 4.0.
