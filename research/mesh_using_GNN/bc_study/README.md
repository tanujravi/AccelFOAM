# BC study: does an inlet boundary condition alone move the GAMG optimum?

**Motivation.** In the micro-channel family study (`../family_study/`), the two shapes whose campaign optimum differed from nominal's were exactly the two run at a different (scaled) flow rate. Geometry and flow rate were confounded there. This study changes **only the inlet boundary condition** on one fixed mesh (pitzDaily, 12,225 cells).

The refinement study's "Re ×2/×½" variants did not test this, because they changed ν with the inlet BC unchanged.

## Variants

`prepare_variants.py` generates the variants. All share the same mesh, ν and solver settings.

| set | solver (shipped smoother = denominator) | variants |
|---|---|---|
| steady | simpleFoam (GaussSeidel), to residualControl | inlet U ×0.1, 0.3, 1, 3, 10 |
| transient | pimpleFoam/RAS tutorial (DICGaussSeidel), to endTime | inlet U ×0.1, 0.3, 1, 3, 5 |
| transient | same | oscillating inlet 10 ± 5 m/s and 10 ± 15 m/s (the latter reverses), period 0.1 s, 3 periods |

How the variants are scaled:
- **Inlet turbulence:** k ×f² and ε ×f³, i.e. constant intensity and length scale.
- **Transient run length:** `endTime = 0.3/f` and initial `deltaT = 1e-4/f`, so every variant covers the same number of flow-through times and starts at the same Courant number.
- **Transient outlet:** `inletOutlet` for U, k and ε in every transient variant, so the inlet is the only difference.

**Transient ×10 was dropped (2026-10-04).** The impulsive 100 m/s start, with the fluid at rest, blows up the tutorial's PISO loop in the first steps. The Courant number reaches 11–90 and deltaT collapses to about 1e-33. A scaled initial deltaT did not help. Fixing it would need other solver settings or an inlet ramp, so the variant would change more than the inlet. It was replaced by ×5, which runs cleanly. Steady ×10 converges and is kept.

## Smoke results (shipped default, one run each, 4–6 at once)

| variant | steps | p iterations | p solve time |
|---|---|---|---|
| steady ×0.1 | 823 | 2,528 | 2.2 s |
| steady ×0.3 | 748 | 2,268 | 1.8 s |
| steady ×1 | 793 | 3,827 | 2.9 s |
| steady ×3 | 824 | 4,305 | 3.2 s |
| steady ×10 | 839 | 4,431 | 3.3 s |
| transient ×0.1 | 1,276 | 24,857 | 33.2 s |
| transient ×0.3 | 1,226 | 23,243 | 31.6 s |
| transient ×1 | 1,208 | 22,260 | 31.7 s |
| transient ×3 | 1,205 | 22,017 | 29.9 s |
| transient ×5 | 1,204 | 22,097 | 30.0 s |
| transient osc ±5 | 1,213 | 28,591 | 37.9 s |
| transient osc ±15 | 1,815 | 42,123 | 57.6 s |

## Campaign results (2026-10-04, 8-way, not yet confirmed)

The 10 steady/transient inlet-speed campaigns finished, with 0 failures. The two oscillating-inlet campaigns were **stopped by request**: osc5 had 4 batches logged and osc15 never started. Rerunning `run_campaigns.sh` would resume them.

Costs are relative to each batch's reference run:

| variant | best config | rel. cost | runner-up family |
|---|---|---|---|
| steady ×0.1 | DIC c2 post1 fin1 | 0.82 | FDIC 0.87 |
| steady ×0.3 | DIC c2 post1 fin1 | 0.83 | FDIC 0.88 |
| steady ×1 | DIC c88 post1 fin2 | 0.64 | FDIC 0.73 |
| steady ×3 | DIC c151 post0 fin1 | 0.64 | FDIC 0.68 |
| steady ×10 | DIC c93 post0 fin1 | 0.63 | FDIC 0.66 |
| transient ×0.1 | DIC c2 post1 fin1 | 0.62 | FDIC 0.66 |
| transient ×0.3 | DIC c33 post1 fin1 | 0.66 | FDIC 0.67 |
| transient ×1 | FDIC c83 post1 fin1 | 0.64 | DIC 0.69 |
| transient ×3 | DIC c15 post0 fin1 | 0.65 | FDIC 0.66 |
| transient ×5 | DIC c139 post1 fin1 | 0.64 | FDIC 0.65 |

- **The inlet speed alone never moved the optimum.** It is always DIC/FDIC (the same algorithm), no pre-sweeps, 0–1 post-sweeps and 1–2 finest sweeps. The coarsest level varies from 2 to 151, which is probably a flat direction (refinement study), to be checked in confirmation.
- **What changes is the gain:** steady 18% at slow inlets vs 36% at fast ones. Transient stays at ~35% throughout.
- **GaussSeidel types are consistently poor in transient runs,** at 1.3–2.0×.
- Together with the micro-channel mass-flow test (`../family_study/README.md`, 2026-10-04): **BCs do not move the optimum; geometry does.**

## Method

The same as the family study:
- **Campaigns:** `../family_study/ax_batch.py`, 8 runs at a time on cores 0–7, Sobol 7 + BO 49. The anchors, the anchors' in-space twins and the 8-config panel are included, and every in-space run is a GP observation. They run through `run_campaigns.sh` as a systemd user unit.
- **Confirmation:** per solver, one shared candidate set re-measured 3 times on every variant, at ≤2 runs at once (8-way load distorts relative costs; see `../family_study/README.md`).
- **Verdict:** the transfer loss of each variant's confirmed optimum on the others, both within the steady set and within the transient set.
