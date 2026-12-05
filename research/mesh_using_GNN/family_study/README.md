# Geometry-family study: does the GAMG optimum move within one family?

The refinement study (`../refinement_study/`) found that perturbing one case does not move the GAMG optimum, while geometry and mesh type do. This study asks the narrower question that decides how to generate new data points: **within one parametric geometry family, does the optimum move between shapes?**

## Cases

The micro-channel thermalShell family. Channel shapes `(a, b, R)` are meshed by the SHK mesher (structured core + gmsh crest cap, extruded in z). They are copied by `prepare_cases.py` from `~/SHK/.../study/03_mesh_independence/<shape>/cases/r0.5`; the SHK tree is only read.

| case | shape | 12-rank wall for 0–1 s (SHK logs) |
|---|---|---|
| `nominal_r05` | a=1.55, b=1.69, R=0.32 | 173 s |
| `extreme_r05` | a=3, b=0.5, R=0.2 | 458 s |
| `case125_r05` | largest channel, scaled ṁ | 130 s |
| `case1_r05` | smallest channel, scaled ṁ | 1,668 s (721 p_rgh iterations / step) |

**Settings (user decisions):**
- the coarsest mesh **r0.5**, since refinement did not move the optimum in the refinement study;
- **t = 0 → 1 s** instead of 10 s. That is 1.25 oscillation cycles (T = 0.8 s), so every flow phase is covered, start-up included.

**Solver setup:** `buoyantPimpleFoam`, as shipped:
- `p_rgh` GAMG with smoother FDIC, tolerance 1e-6, relTol 0.01, and `p_rghFinal` with relTol 0;
- `nCorrectors 8`, `maxCo 3`, adjustable deltaT.

## Method

| | |
|---|---|
| Driver | `../gamg_surrogate_test/scripts/ax_campaign.py` with `--solver buoyantPimpleFoam --field p_rgh --criterion endTime --default-smoother FDIC` |
| Runs | serial, 1 core each |
| Objective | profiled `fvMatrix::solve.p_rgh` time over 0–1 s (covers the `p_rgh` and `p_rghFinal` solves) |
| Success | the run reaches `End` without divergence |
| Denominator | the shipped config (FDIC). Stock GaussSeidel is an anchor |
| Search space | the refinement study's 6 parameters, for comparability |
| Panel | `panel_ax.json` = the first 8 configs of the refinement-study panel, run on every shape |
| Confirmation | `confirm.py --study <this dir> ...` with 3 repetitions, to remove the winner's curse |

**Step-count check:** deltaT is adjustable, so `simple_iterations` (time steps) is compared with the default's. A config that changes it by more than 0.5% changed the work, not just the speed.

## Steps

1. Prepare the cases: `python prepare_cases.py --write`. **Done.**
2. Generalise the tooling (field / criterion / default smoother). **Done.** Tests:
   - `test_parse_log.py`;
   - `test_gamg_config_field.py <original gamg_config_full.py>`.
3. Smoke test and cost on nominal: `python smoke.py nominal_r05 --cores 0`.
4. Nominal campaign, then the other shapes, then confirmation and report. Ask before each.

## Log

**2026-10-03, smoke test (nominal, idle, 1 core).**
- All runs reach t = 1, with 2,131 time steps for every config.
- Shipped FDIC: p_rgh 41.1 s and 41.7 s (1.5% repeat noise), 78 s wall, so p_rgh is 53% of wall time.
- Stock GaussSeidel takes 1.64× the shipped p_rgh time.
- Serial is faster than the original 12-rank run (78 s vs 173 s): at 5k cells, 12 ranks spend their time communicating.

**2026-10-03, nominal campaign** (`ax_batch.py`, 8 runs at a time on cores 0–7).
- 88 runs, 0 failed, all with 2,131 steps.
- Best: **DIC/FDIC with nCellsInCoarsestLevel 2, nPostSweeps 1, nFinestSweeps 1, at 0.92 of shipped**. DIC and FDIC give identical iteration counts.
- Best per family: DICGaussSeidel 1.08, nonBlockingGaussSeidel 1.13, symGaussSeidel 1.22, GaussSeidel 1.24.
- **Load matters.** Under 8-way load the default's p_rgh time is 91–99 s, against 41 s idle, and relative costs change: stock GaussSeidel is 1.35× under load against 1.64× idle.
- So the 8-way campaigns only *find candidates*. Cross-shape verdicts must come from confirmation runs at low concurrency.

**Driver bug, fixed after the nominal campaign.**
- The shipped config and the anchors use stock `maxPre/PostSweeps 4`. The search space fixes them at 10.
- With `postSweepsLevelMultiplier 1`, the coarse levels then get different sweep counts: 130,151 vs 125,683 p_rgh iterations for "the same" FDIC c10.
- The nominal campaign gave 23 such runs to the GP with in-space labels. `ax_batch.py` now gives the GP only runs whose config is exactly the labelled point (`in_space`).
- The per-batch reference is now the in-space default, so every batch run still informs the GP.
- The shipped config is tied in through the anchor and noise runs.
- The nominal candidates are real measurements, so the campaign was not re-run. Confirmation decides.

**2026-10-04, mass-flow test** (`make_mdot_variants.py`, `run_mdot.sh`; 8-way campaigns, not yet confirmed).

The question: case125 and case1 ran at the SHK "scaled" ṁ, which puts every shape at nominal's velocity. Did their different optima come from geometry or from flow rate? To separate the two, ṁ was varied on a fixed geometry. 0 failures; step counts are constant within each variant.

| variant | steps | best (rel. to batch reference) | best per family |
|---|---|---|---|
| nominal ×0.091 | 268 | DIC c2 post1 fin1, 0.92 | DIC 0.92, FDIC 0.93, others ≥1.11 |
| nominal ×0.3 | 725 | FDIC c2 post0 fin1, 0.88 | FDIC 0.88, DIC 0.90, others ≥1.03 |
| nominal ×1 | 2,131 | DIC c2 post1 fin1, 0.92 | DIC/FDIC 0.92, others ≥1.08 |
| nominal ×3.47 | 6,358 | DIC c2 post0 fin2, 0.87 | DIC 0.87, FDIC 0.88, others ≥1.03 |
| case125 at template ṁ (×0.29) | 702 | nonBlockingGS c40 post1 fin1, 0.78 | nBGS 0.78, GS 0.80, **DIC 0.81**, FDIC 0.99 |
| case125 at scaled ṁ (×1) | 1,987 | nonBlockingGS c2 post1 fin2, 0.74 | nBGS 0.74, GS 0.78, **DIC 0.94**, FDIC 0.99 |

- **Nominal: flow rate does not move the optimum.** Over a 38× range of ṁ (268 to 6,358 steps), it is always DIC/FDIC with coarsest level 2, no pre-sweeps, 0–1 post-sweeps and 1–2 finest sweeps. The available gain stays at 8–13%.
- **case125: the GaussSeidel family still wins at the lower flow rate, but DIC catches up.** At the scaled ṁ, DIC is 27% behind the best (0.94 vs 0.74). At the template ṁ it is only 4% behind (0.81 vs 0.78), which is close to the 8-way noise. So flow rate *modulates* case125's preference without reversing it in these data.
- **Verdict so far: geometry sets the optimum; flow rate mostly changes how much a config gains.** Agrees with the pitzDaily BC study, where inlet speed ×0.1–×10 never moved the optimum.
- **Confirmation needed** for case125 at the template ṁ: the 4% margin between nonBlockingGaussSeidel and DIC is too small to trust from 8-way campaign data.

## Caveats

- r0.5 has not been checked against r1 for this transient solver.
- Runs are serial, not the production 12 ranks.
- The 0–1 s window includes the start-up transient.
- At most 4 shapes.
