# Delamination validation

Predicts DCB, ENF and lever-loaded MMB tests with the sharp-interface phase-field model (`fea_engine.phase_field_specimens`) and compares them with two
published data sets.

```
python run_validation.py peek             # AS4/PEEK, about 1.5 minutes on 4 cores, no data files needed
python run_validation.py carbon           # carbon/epoxy fabric, about 10 minutes
python run_validation.py carbon --quick   # coarser mesh, about 3 minutes
```

`materials.py` holds the published inputs. The raw carbon/epoxy curves are not in the repository; `data/README.md` says where to get them.

## AS4/PEEK (unidirectional), nothing fitted

![AS4/PEEK](as4_peek_validation.png)

| Test | Measured peak (N) | This model | B-K law | With NASA's lever length | NASA cohesive model (2002) |
|---|---|---|---|---|---|
| DCB | 147.1 | -8.6% | -8.6% | -8.6% | +4.2% |
| MMB 20% | 108.1 | -4.6% | -8.1% | -16.3% | -19.6% |
| MMB 50% | 275.4 | -1.2% | -4.7% | -7.0% | -14.1% |
| MMB 80% | 518.7 | -10.9% | -12.1% | -13.1% | -7.5% |
| ENF | 734.0 | -10.4% | -10.4% | -10.4% | -5.2% |
| Mean absolute error | | 7.1% | 8.8% | 11.1% | 10.1% |

- NASA used a longer lever that leaves out the lever weight. With the same lever this model is about as accurate as theirs, not better.
- The lever weight is not modelled, so the MMB errors are uncertain. One specimen was tested per mode ratio.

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
- T. Bru et al., Data in Brief 6 (2016) 680-695, CC BY 4.0.
