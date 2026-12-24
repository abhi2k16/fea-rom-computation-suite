# Epoxy validation: viscoelastic and viscoplastic models against tests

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
