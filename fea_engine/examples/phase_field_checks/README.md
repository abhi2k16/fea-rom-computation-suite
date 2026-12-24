# Checks of the bulk phase-field model

```
python independent_check.py     # about 4 minutes
python fibre_kink.py            # about 45 minutes on 4 cores; --h 0.01 is much faster but coarse. Writes fibre_kink.png
```

## Two solvers, same problem

`independent_check.py` contains a second phase-field solver that shares no code with `fea_engine.phase_field`: full 3x3 tensors, numerical eigenvectors, its own
element, and a general-purpose optimiser instead of Newton's method. Both get the same mesh (12 x 12), load steps and tolerances.

| Case | Peak load, package / reference (kN) | Largest load difference |
|---|---|---|
| Tension, AT2, spectral split | 0.43390 / 0.43390 | 0.25% of the peak |
| Shear, AT2, spectral | 0.40304 / 0.40304 | 0.84% |
| Shear, AT1, amor | 0.38454 / 0.38454 | 0.37% |
| Tension, AT1, no split | 0.65422 / 0.65422 | 0.32% |
| Tension, ply at 30 deg, He-Shao split | 0.26967 / 0.26967 | 0.13% |
| Shear, ply at 30 deg, He-Shao split | 0.28698 / 0.28698 | 0.24% |

The largest differences appear in the steps after the sudden failure, where the result depends on when the iterations stop. This checks the implementation, not the physics. Both solvers
were written in this project, so a shared misunderstanding of a formula would not show up.

## Crack turning towards the fibres

`fibre_kink.py` compares the kink angle with Griffith's criterion (largest G / Gc over all directions). The elasticity is isotropic; the toughness is `ratio` times higher across the fibres.

| Fibres, toughness ratio | Kink angle, phase field | Griffith theory | Load at the kink / isotropic, phase field | Theory |
|---|---|---|---|---|
| isotropic | 0 deg | 0 deg | 1.00 | 1.00 |
| 30 deg, 1.5 | 14 | 16 | 1.10 | 1.04 |
| 30 deg, 2 | 19 | 22 | 1.20 | 1.05 |
| 30 deg, 3 | 26 | 27 | 1.32 | 1.06 |
| 45 deg, 2 | 28 | 32 | 1.20 | 1.12 |
| 60 deg, 2 | 36 | 40 | 1.22 | 1.22 |
| 60 deg, 3 | 47 | 52 | 1.37 | 1.28 |

![Cracks turning towards the fibres](fibre_kink.png)

The angles are 1 to 5 degrees low and the loads up to 25% high. A finite `ell` (0.02, kink length about 0.2) is the likely reason: with a larger `ell` on a smaller plate the angles were
further off. A converged run in `ell` was not made.
