# Epoxy validation: viscoelastic and viscoplastic models against tests

| Data | Result |
|---|---|
| SR 1500 epoxy, up to 2% strain (below) | viscoplastic model predicts seven tests within 1 to 5% |
| **LY556 epoxy and T700/LY556 ply ([second part](#ly556-epoxy-and-ply))** | ply stiffness and slow pull predicted; **creep at 50 °C and damping in cyclic shear are far off** |
| E-862 and PR-520 epoxies, NASA ([third part](#e-862-and-pr-520-epoxies-nasa)) | damping in small vibrations predicted; relaxation half as large as measured; shear does not predict tension |
| **All of them, one model ([fourth part](#one-model-for-all-stress-activated-relaxation))** | **four numbers per resin; most predictions within 1 to 15%; the ply loop is still 2 to 3.5 times too small** |
| **Ply strength ([fifth part](#strength-of-the-ply-epoxy-or-bond))** | **strength across the fibres needs a weak bond, also with random fibres and cooling stresses; shear strength (50 to 55 MPa, measured 52 +- 5) follows once the epoxy can soften and crack, see [below](#epoxy-that-softens-and-cracks); the shear loop is not explained** |
| **Ply pressed across the fibres ([details](#pressed-across-the-fibres))** | **predicted 126 to 164 MPa, 132 to 141 in larger cells, against 164 +- 8 measured: too low without friction on broken bonds** |
| **Bond data from tests on single fibres ([last part](#bond-strength-and-friction-from-tests-on-single-fibres))** | **compression 153 MPa with 92 MPa sliding strength and friction 0.35 (7% low), 132 MPa with 63 MPa (20% low); shear and tension hardly change** |

The first three parts test the general viscoelastic and viscoplastic models and show what epoxy needs in addition: relaxation that speeds up with stress and yielding that depends on pressure. The fourth part adds both. The fifth uses the result inside a ply.

## SR 1500 epoxy

Compares `fea_engine.viscoelasticity` and `fea_engine.viscoplasticity` with room-temperature tension tests on SR 1500 / SD 2503 epoxy
(Guedes & Morais 2025, [Materials 18:404](https://doi.org/10.3390/ma18020404), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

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

Data: Koch et al. (2019) [Materials 12:1727](https://doi.org/10.3390/ma12111727), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Curves were read from the figures (about +-1 MPa). Both models were fitted to the two faster pulls of the pure epoxy only (the linear one up to 1.6% strain). Everything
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

## E-862 and PR-520 epoxies (NASA)

```
python nasa_validation.py         # about 5 seconds
```

![E-862 and PR-520 epoxies](nasa_validation.png)

Data: Gilat, Goldberg & Roberts (2005) NASA/TM-2005-213595, extracted from the vector graphics of the report. Shear curves are means of 2 to 6 tests.

| Linear viscoelastic, two numbers fitted to the storage modulus | E-862 predicted / measured | PR-520 predicted / measured |
|---|---|---|
| Loss modulus at 1.6 Hz, 30 °C (damping) | **15.6 / 16.5 MPa** | **23.8 / 21.5 MPa** |
| Stress lost in 1 hour at 1% strain | 5.3 / 10.0% | 8.0 / 13.1% |

| Viscoplastic, fitted to the slowest and fastest shear test | E-862 | PR-520 |
|---|---|---|
| Shear at the middle speed (2.5 per s), rms error | 9% | 15% (18% low at 15% strain) |
| Slow pull, predicted from shear, rms error | 20% | 23% |
| Slow pull, stress at the last point | +2% | +17% |

- **Damping in small vibrations follows from the stiffness** measured at different frequencies, within 5 to 11%.
- **Relaxation at 1% strain is almost twice as large as predicted** from vibrations at 0.2% strain. This agrees with the LY556 result: epoxy relaxes faster at higher stress, which a linear model cannot show. Part of the difference may come
  from the different test machines.
- **Speed:** one power law cannot fit seven decades of strain rate. The stress grows faster between 0.0001 and 2 per s than the model allows.
- **Pressure:** the ratio of strength in slow tension to slow shear is 1.42 for both resins, against 1.73 for a material that does not feel pressure. Tension lowers the strength. The corresponding coefficient is 0.13; the report gives
  0.126 for PR-520. The E-862 pull test ended by fracture, so its ratio is a lower limit.
- **Caution with the early part of the shear curves.** They start at about 650 MPa, while the vibration and pull tests of the same report give about 1100 MPa. Shear strain was measured by the rotation of the ends of a short tube, so it
  probably contains some deformation outside the measured length. That accounts for much of the error of the pull prediction at small strain.
- **Consequence for the ply in cyclic shear above.** Damping of these epoxies in small vibrations (loss / storage 0.015 to 0.019) is about five times smaller than that of the T700/LY556 loop (about 0.09). So the large loop comes from stress level,
  the ply itself or the measurement, not from ordinary small-strain damping.

## One model for all: stress-activated relaxation

```
python glassy_polymer_validation.py          # about 50 seconds
python glassy_polymer_validation.py --fit    # fits again first, about 4 minutes
```

![Glassy polymer model against all data sets](glassy_polymer_validation.png)

`GlassyPolymerMaterial`: all relaxation times shrink together as the stress grows (Eyring), and tension counts more than compression. Four numbers are fitted per resin; the viscoplastic model above needed seven. The pressure
coefficient 0.13 is the same for all resins and was derived from the ratio of slow tension and shear strength in the NASA report.

| Resin | Test | | Model | Test result |
|---|---|---|---|---|
| SR 1500 | three calibration tests | fitted | 1 to 2% rms error | |
| | two slower pulls, three relaxation tests | predicted | **1 to 2%** | |
| | creep 24 h, stepped creep | predicted | **4.2%, 3.8%** | |
| LY556 | two faster pulls | fitted | 3 to 4% | |
| | creep strain at 50 °C, 1000 / 3500 s | fitted | 2.38 / 2.53% | 2.14-2.64 / 2.30-2.80% |
| | slowest pull | predicted | **6%**, end point +1% | |
| | T700 ply in cyclic shear, area at 6 / 0.01 Hz | predicted | **0.67 / 1.17 MPa%** | 2.37 (frequency not given) |
| | same, slope at 6 / 0.01 Hz | predicted | 3.86 / 3.27 GPa | 3.33 |
| E-862 / PR-520 | slow pull | fitted | 1.0 / 3.9% | |
| | loss modulus | predicted | **15.8 / 26.2 MPa** | 16.5 / 21.5 |
| | stress lost in 1 h | predicted | **10.7 / 11.6%** | 10.0 / 13.1% |
| | shear at 15% strain, 1.3e-4 per s | predicted* | +7 / +8% | |
| | same, 2.5 per s | predicted | **+1 / +1%** | |
| | same, 700 per s | predicted | **-14 / -10%** | |

\* Not fully independent: the pressure coefficient was derived from this strength.

- **The ply loop was the independent check, and it is not reproduced.** The model that now matches the epoxy still gives 2 to 3.5 times too little energy loss in the ply. So the epoxy alone probably does not explain it. Candidates:
  sliding or damage at the fibre surface, matrix cracks, friction, or a phase lag in the strain measurement. The paper does not give the test frequency, which matters by a factor of two.
- **LY556 is the weakest fit.** Its predicted damping in small vibrations (loss / storage 0.048) is about three times that of the NASA resins, which suggests that the fit pushes too much relaxation into short times. A vibration test on
  LY556 would settle this.
- **At small shear strains** the model is stiffer than the NASA shear tests, as expected from the measuring method (see above).
- **Not tested:** unloading, compression, damage.

## Strength of the ply: epoxy or bond?

```
python ply_strength.py            # about 3 minutes
```

![Strength and shear loop of a T700/LY556 ply](ply_strength.png)

Unit cell with the epoxy of the previous part and a bond at the fibre surface that can open, slide and rub (`BondedCell`). A curve counts as broken at the first load drop of 2% or when the epoxy reaches its own strength of
74.5 MPa, measured with the pressure-dependent stress of the epoxy model. This rule was fixed before the bond was fitted.

| T700/LY556 | Across the fibres (pull along x / y) | Shear |
|---|---|---|
| Measured (Koch et al. 2019) | 36.2 +- 5.3 MPa | 52.2 +- 5.4 MPa |
| Perfect bond, nothing fitted | 61 / 77 MPa, epoxy breaks | **48 MPa**, epoxy breaks |
| Bond 33 MPa in opening and sliding, 2 J/m2 | 33 / 34 MPa, bond breaks | 29 MPa, bond breaks: too low |
| Bond 33 MPa in opening, 99 MPa in sliding, 2 J/m2 | 43 / 37 MPa, bond breaks (fitted) | **49 MPa**, epoxy breaks |

- **Shear strength looks right here, but only because the packing is regular.** With random fibres the same rule gives 30 to 32 MPa, see the next part. The 48 MPa is not a reliable prediction.
- **Across the fibres the bond breaks first.** The fitted opening strength is about 33 MPa. It depends on the assumed toughness: with 5 J/m2 the same bond gives 44 / 51 MPa. Only the combination is determined, not both numbers.
- **The bond must be stronger in sliding than in opening**, by a factor of about 2 or more. Otherwise the ply would break in shear far below the measured strength.
- **The same resin in another ply supports this.** The datasheet of LY 556 / HY 917 (Ciba 1998) gives 77 to 85 MPa across the fibres for a T300 ply, in the range of the perfect bond. The bond of the T700 ply seems weaker, or its
  specimens contained flaws.
- **The wide shear loop is still not explained.** At the load of the loop (up to 37 MPa) a bond that is strong enough for the measured shear strength is almost intact, so friction has nothing to act on: loop area 0.83 against 2.37 MPa%. So
  neither the epoxy nor the bond accounts for it. What remains: damage that builds up over many cycles, slip or edge effects in the specimen, or a delay in the strain measurement.
- **Simplifications:** regular packing (the two pull directions show how much it matters), no stresses from cooling after cure, nominal fibre data, no real crack growth through the epoxy.

## Random fibres and cooling stresses

```
python ply_random_fibres.py       # about 10 minutes on 4 cores, finished cases are kept in cache/
```

![Random fibres and cooling stresses](ply_random_fibres.png)

Same epoxy, bond and failure rule, but cells with 6 randomly placed fibres (smallest gap 0.42 um) and cooling by 100 K after cure. Three arrangements were computed.

| Strength (MPa) | Across the fibres (x and y) | Shear: most loaded 2% / 10% / 25% of the epoxy at its strength |
|---|---|---|
| Measured | 36.2 +- 5.3 | 52.2 +- 5.4 |
| Regular packing | 43 / 37 | 48 / 49 / 50 |
| Random | **36 to 39** | **30-32 / 39-41 / 48-50** |
| Regular, with cooling | 46 / 41 | 43 / 44 / 45 |
| Random, with cooling | **40 to 42** | 30 / 36-38 / 44-46 |

- **Across the fibres the result is robust:** all random arrangements lie within 3 MPa of each other. The bond of 33 MPa still fits; cooling presses the epoxy onto the fibres and adds 3 to 5 MPa, to the upper end of the measured range. With
  cooling, a slightly weaker bond would fit better.
- **Shear strength is not predicted by this rule.** In a random ply the epoxy in the narrow gaps is overstressed long before the rest. Depending on how much epoxy has to reach its strength, the answer is anything from 30 to 50 MPa. This is not a
  mesh effect: 0.6 um elements give the same values as 1.05 um. Epoxy also bears far more strain in shear than in tension (over 15% in the NASA tests), so a stress limit taken from tension is too strict here. A real prediction
  needs an epoxy that softens and cracks: next part.
- **The wide loop in cyclic shear is not caused by random packing either.** With random fibres (perfect bond, 6 or 8 fibres) the area in the third cycle is 0.76 to 0.81 MPa% at 6 Hz and 0.95 to 1.01 at 0.1 Hz, against 2.37 measured.

## Epoxy that softens and cracks

```
python ply_cracking.py       # about 40 minutes on 4 cores, finished cases are kept in cache/
```

![Epoxy that softens and cracks](ply_cracking.png)

Same cells, epoxy, bond and cooling. The epoxy now loses its strength gradually (`CrackingMaterial`), with two numbers from tests of the pure resin: strength 74.5 MPa (Koch et al. 2019) and toughness 92 J/m2 (Huntsman datasheet for
LY 556 / Aradur 917 / DY 070: 88 to 96 J/m2, read from a search extract of the datasheet). The failure rule is no longer needed: strength is simply the largest load. Nothing was fitted to the shear strength.

| Largest load (MPa) | Shear | Across the fibres (x and y) |
|---|---|---|
| Measured | 52.2 +- 5.4 | 36.2 +- 5.3 |
| Regular packing | 51 | 43 / 37 |
| Random, three arrangements | **52 to 55** | 36 to 38 |
| Regular, with cooling | 49 | 45 / 41 |
| Random, with cooling | **50 to 54** | 40 to 41 |

| Shear, random cell 0, no cooling | Largest load (MPa) | Load at 50% local strain |
|---|---|---|
| Strength 74.5 MPa, toughness 92 J/m2 | 51.5 | 49.8 |
| Toughness 184 / 46 J/m2 | 52.1 / 50.3 | 50.4 / 48.2 |
| Toughness 9.2 J/m2 (ten times lower) | 40.9 | 40.5 |
| Strength 88 MPa | 60.2 | 55.8 |
| Smaller elements, 0.7 instead of 1.05 um | 51.4 | 47.9 |

- **Shear strength is reproduced, and hardly depends on the arrangement of the fibres.** Narrow gaps are overstressed early (30 MPa), but they pass load on to the rest of the epoxy instead of breaking.
- **Why it works, and a simple rule:** the gaps (about 1 um) are far smaller than the length over which this epoxy cracks (`E G / strength^2`, about 60 um). Between the fibres it therefore behaves as if it flowed at constant stress. The ply fails
  when the epoxy has reached its shear strength almost everywhere along a path between the fibres: `strength * (1 + 0.225) / sqrt(3)` = 0.71 x 74.5 = 53 MPa. The cell calculation stays within 5 MPa of this value.
- **So the epoxy strength decides, not the toughness.** Halving or doubling the toughness changes the result by 1 MPa. That strength is the weak point: 74.5 MPa is the mean of small tension specimens, which break at flaws, while single pulls in the same paper
  reached 82 to 90 MPa. With 88 MPa the ply would reach 60 MPa, slightly above the measured range.
- **Large local strains:** at the largest load the most stretched point has a strain of 50 to 90% in the random cells. Epoxy fibres of 0.1 mm reach 20 to 42% in tension in published tests, so this is at or beyond what the material can bear, and beyond small-strain
  theory. Counting the load at 50% local strain lowers the strength by at most 2 MPa (3.5 MPa with the smaller elements).
- **Across the fibres nothing changes:** the bond breaks before the epoxy.
- **The shear loop is still not explained:** 0.92 to 0.96 MPa% in the third cycle at 6 Hz after cooling, against 2.37 measured.
- **Simplifications:** one damage variable for all directions, the same toughness in opening and sliding, nominal fibre data, pressure coefficient 0.13 taken from two other epoxies, hardener of the ply not named in the paper.
- **Larger cells confirm these values:** with 12 instead of 6 fibres (two arrangements, no cooling) the ply reaches at least 54 MPa in shear, and 35 and 37 MPa across the fibres.

## Pressed across the fibres

```
python ply_compression.py       # about 70 minutes on 4 cores, finished cases are kept in cache/
```

![Ply pressed across the fibres](ply_compression.png)

A test of the model without any new or fitted number: same epoxy, bond, cells and cooling, no friction. Measured: 164.4 +- 7.9 MPa (Koch et al. 2019).

| Largest load (MPa) | No cooling | With cooling |
|---|---|---|
| Regular packing, along x / y | 190 / 160 | 188 / 159 |
| Random, 6 fibres, three arrangements, x and y | 142 to 164 (mean 150) | **126 to 160 (mean 137)** |
| Random, 12 fibres, three arrangements, x | 132, 133, 141 | not computed |

| Random cell 0 along x, no cooling: change of one number | MPa |
|---|---|
| As predicted | 150 |
| Friction 0.2 / 0.4 on broken bonds | 177 / 185 |
| Bond that never breaks | 197 |
| Bond 66 instead of 99 MPa in sliding | 120 |
| Epoxy strength 88 instead of 74.5 MPa | 152 |
| Epoxy toughness 46 or 184 J/m2; elements 0.8 um | 150 |
| Epoxy strength without the effect of pressure | 92 |

- **The prediction misses.** Random cells give 126 to 164 MPa, on average 9% (no cooling) to 17% (with cooling) below the measured mean, and larger cells are lower still. The order of magnitude and the mechanism are right, the number is not.
- **The effect of pressure on the epoxy is confirmed.** Without it the ply would fail at 92 MPa, far below the test. The coefficient 0.13 came from two other epoxies.
- **The bond decides, not the epoxy.** It slides loose first, then the load drops. Its sliding strength of 99 MPa was never measured or fitted, only bounded from below by the shear tests, and it moves the result strongly.
- **Friction is the most likely missing part.** Pressed faces rub, and the prediction leaves that out. With a friction coefficient of 0.4 one 12-fibre cell with cooling reaches 153 MPa (run separately), just below the measured range. This is an assumption made after seeing
  the result, not a prediction. A higher sliding strength of the bond would have a similar effect, and this test alone cannot separate the two.
- **Cell size matters here,** unlike in shear and tension: the load drops as soon as one path of loose fibres forms, which is more likely among many fibres. Values from cells with 6 fibres are too high by about 10%.
- **Simplifications:** small strain, bond without its own dependence on pressure, periodic cell (which restricts the angle of a slip band).

## Bond strength and friction from tests on single fibres

```
python ply_measured_bond.py       # about 1 hour on 4 cores; can be stopped and started again
```

![Ply with bond data from tests on single fibres](ply_measured_bond.png)

The previous part left two unknowns: sliding strength of the bond and friction. Both can be measured by pushing single fibres out of a thin slice. The values were chosen before the first run and not changed afterwards:

| Set | Sliding strength | Friction | Source |
|---|---|---|---|
| A | 92 MPa (88.5 to 95.5) | 0.35 | push-out, HF40S fibre (T800 grade) / epoxy: [Dong et al. 2026](https://doi.org/10.1016/j.engfailanal.2026.110753), from the abstract |
| B | 63 MPa (+- 5) | not measured, 0.35 as in A | push-in, T800 / epoxy: [Rodriguez et al. 2012](https://oa.upm.es/16002/1/INVE_MEM_2012_132076.pdf) |

Largest load (MPa) in three random arrangements with cooling; 12 fibres in compression, 6 otherwise:

| | Compression | Shear | Tension across the fibres |
|---|---|---|---|
| Measured | 164.4 +- 7.9 | 52.2 +- 5.4 | 36.2 +- 5.3 |
| Before: 99 MPa, no friction | 133 / 125 / 140, mean 133 | mean 51 | mean 41 |
| **A** | **150 / 157 / 152, mean 153** | mean 51 | mean 40 |
| **B** | **129 / 134 / 133, mean 132** | mean 51 | mean 39 |

- **Set A closes about two thirds of the gap.** The mean is 7% below the measured mean and just outside the measured range (156.5 to 172.3); one of three arrangements is inside.
- **Set B does not:** 20% too low. Shear and tension cannot tell the two sets apart, compression can. It favours the stronger bond, but this is no proof: more friction would have the same effect.
- **The spread of the published values is the main uncertainty.** Other push-out tests give 93 and 122 MPa for two fibres in one resin ([Ghaffari et al. 2023](https://doi.org/10.3390/molecules28052049)), and no value for T700/LY556 was found. Choosing between them by the result would be fitting.
- **All three strengths with one set of numbers (A):** compression -7%, shear -1%, tension +12%. Only the opening strength of the bond (33 MPa) was fitted, to the tension test and without cooling.
- **What is left out:** bond strength does not grow with pressure, the friction coefficient is the same along and around the fibre, small strain, periodic cell.
