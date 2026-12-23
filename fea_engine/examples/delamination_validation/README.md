# Delamination validation

Predicts DCB, ENF and lever-loaded MMB tests with the sharp-interface phase-field model (`fea_engine.phase_field_specimens`) and compares them with two
published data sets.

```
python run_validation.py peek             # AS4/PEEK, about 9 minutes on 4 cores, no data files needed
python run_validation.py carbon           # carbon/epoxy fabric, about 10 minutes
python run_validation.py carbon --quick   # coarser mesh, about 3 minutes
```

`materials.py` holds the published inputs. The raw carbon/epoxy curves are not in the repository; `data/README.md` says where to get them.

## AS4/PEEK (unidirectional)

![AS4/PEEK](as4_peek_validation.png)

Error in peak load. The fourth column is the prediction: published inputs only, nothing fitted.

| Test | Measured peak (N) | 2002 report's inputs, no lever weight | **With lever weight and the laboratory's E11** | Same, B-K law | Same, near-linear softening *(chosen afterwards)* | NASA cohesive model (2002) |
|---|---|---|---|---|---|---|
| DCB | 147.1 | -8.6% | **-6.5%** | -6.5% | -1.9% | +4.2% |
| MMB 20% | 108.1 | -4.6% | **-4.3%** | -8.0% | +0.2% | -19.6% |
| MMB 50% | 275.4 | -1.2% | **-0.1%** | -3.5% | +4.4% | -14.1% |
| MMB 80% | 518.7 | -10.9% | **-9.9%** | -11.1% | -3.7% | -7.5% |
| ENF | 734.0 | -10.4% | **-9.8%** | -9.8% | -1.9% | -5.2% |
| Mean absolute error | | 7.1% | **6.1%** | 7.8% | 2.4% | 10.1% |

- **Lever weight.** The laboratory's report (Reeder 1992) gives 1.85 lb (8.23 N) and its centre of gravity. The weight loads the specimen but is not in the measured load, so it
  lowers the predicted peaks by 1 to 2%. Alone it makes the agreement worse (mean error 8.2%).
- **Stiffness.** The same report gives E11 = 128.9 GPa, measured in bending on this material. The 2002 report uses 122.7 GPa. The higher value raises the peaks by about 2.3%.
- **Softening law.** The remaining error is mostly the long tail of the default law (`p = 1.5`). With nearly linear softening (`p = 1.1`), the type of law the NASA model uses, the mean
  error is 2.4%. This was found after comparing with the tests, so it is an explanation, not a prediction. On the carbon/epoxy data below, which played no part in finding it, `p = 1.1`
  brings five of six peak loads closer to the tests by 1 to 7 percentage points and moves one away by 2 (coarser mesh, not part of the script).
- **NASA's model** used a longer lever and no weight. With that lever and no weight this model has a mean error of 11.1%, so the two are about equally accurate on equal terms.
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
- The model is 5 to 25% stiffer than the tests. Test-rig compliance is a likely reason, but it was not reported.

## Sources

- P. P. Camanho, C. G. Davila, NASA/TM-2002-211737 (2002).
- J. R. Reeder, NASA TM 104210 (1992): stiffness, lever weight, test procedure.
- T. Bru et al., Data in Brief 6 (2016) 680-695, CC BY 4.0.
