# Delamination with reduced arms

What can be reduced when a crack grows? The arms of a delaminating laminate are elastic and never change. Only the interface breaks. This example reduces the arms, keeps the interface, and compares the result with the full model and with POD.

```
OMP_NUM_THREADS=1 python run_example.py        # about 40 minutes the first time, almost all of it for the full models; finished cases are kept in cache/
python run_example.py 500                      # stops after 500 seconds; call again to continue
```

![Delamination with reduced arms](delamination_rom.png)

| File | Content |
|---|---|
| `condensed_delamination.py` | `CondensedDelamination` (exact reduction of the arms) and `PodDelamination` (trained modes) |
| `run_example.py` | all cases, tables and the figure |

## The idea

For the separations `d` of the interface, the forces `q` that hold it together and the load displacement `v`: `d = d0 v - F q`. The compliance `F` of the arms is computed once. It does not know the law of the interface.

Broken pairs of nodes carry nothing and are dropped. Intact pairs far from the front, and broken pairs that are pressed together, are linear springs and are eliminated. Only a window of 2 mm around the front enters Newton's method. After each step the pairs outside are checked against their strength and for contact; if one fails, it joins the window and the step is repeated. No training is needed.

## Condensed arms against the full model

One thread, times in seconds. Both problems are those of `fea_engine/examples/delamination_3d`.

| Problem | Unknowns: all / interface / largest window | Full | Preparation + run | Faster | Load error: median / largest |
|---|---|---|---|---|---|
| Beam 20 mm wide, 0.75 mm elements | 6,048 / 1,008 / 162 | 331 | 1 + 4 | 68 times | 0.0001% / 2.7% |
| 0.5 mm | 10,692 / 1,782 / 336 | 255 | 5 + 10 | 17 times | 0.0001% / 1.2% |
| 0.5 mm, 4 layers per arm | 17,820 / 1,782 / 336 | 553 | 11 + 7 | 31 times | 0.0002% / 1.5% |
| 0.375 mm | 16,632 / 2,772 / 570 | 127 | 11 + 10 | 6 times | 0.0001% / 0.0002% |
| Plate with circular delamination, 1 mm | 18,432 / 3,072 / 861 | 117 | 13 + 14 | 4 times | below 0.0001% |

- **The answer is the same.** At the end the same interface points are broken in every case.
- **The errors of 1 to 3% occur only in steps in which the crack jumps** or the step has to be halved. The interface has a small viscosity per step, and the two models take different sub-steps. Condensed models with different windows, whose equations are identical, differ from each other by the same amount. After the jump the curves agree again.
- **The gain varies because the full model varies.** It is largest where the crack jumps, because the full solver then needs many iterations. Without jumps it is 4 to 6 times.
- **Without the window** (all intact pairs in Newton's method) the beam with 0.5 mm elements takes 45 instead of 15 seconds.

**Closed cracks need care.** A first version put every broken pair that closed back into the window. The plate, whose faces slide on each other in contact, then took 493 seconds, longer than the full model. Treating closed pairs as springs solved it.

## POD modes, trained on the full model

Beam, 0.5 mm. All interface points are evaluated; only the arms are projected.

| Used for | 5 modes | 10 | 20 | 40 |
|---|---|---|---|---|
| the training run itself | 20% | 4.0% | 0.7% | 0.3% |
| another toughness (0.40 instead of 0.28 N/mm) | | 4.0% | 0.8% | 1.1% |
| the second half of the growth, trained on the first | 70% | 65% | 64% | 64% (26 modes) |

Largest error of the load. A basis that has never seen the crack beyond a point cannot open it there: the beam seems to stop cracking, and the load goes on rising. More modes do not help. The error indicator of the training (the singular values) gives no warning. Inside the trained range POD is accurate and takes 5 to 15 seconds, but the training run costs as much as the full model.

**Trained while it runs** (`rom_engine.adaptive_rom`, 8 full steps first, then one full step after every 1, 2 or 4 reduced ones): 42, 27 and 21 seconds, with largest errors of 8.5, 17 and 40%. The crack can only follow at the full steps.

## Many interfaces, one set of arms

The compliance does not depend on the interface. 24 combinations of toughness and strength took 4 seconds of preparation and 99 seconds for all runs. Each full run takes minutes.

## Limits

- The arms must stay linear elastic with small displacements. Ply cracks, plasticity and large deflections change `F`.
- `F` is a full matrix over the interface: 75 MB for 3,072 unknowns, but 80 GB for 100,000. Preparation needs one solve per interface unknown. For large interfaces only the part where the crack can go should be kept.
- The time of the full model depends on its solver. `DelaminationFE3D` reuses factorisations; a better solver for jumps would reduce the gain.
- The last steps of the beam run into the coarse mesh beyond 40 mm; this affects all models alike.
- This is an example, not yet part of the package.
