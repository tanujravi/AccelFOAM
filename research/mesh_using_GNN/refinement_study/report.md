# Overnight study: do refinement, jitter and other variations generate new data points?

**Status: complete.** Finished 2026-10-03 08:22, and every comparison is
confirmed. Full tables are in `results/analysis.md`; section **Q8** contains
the confirmed comparisons. Incidents are in `logs/notes.txt`.

## Answer in one paragraph

**Perturbing one case does not create new data points for the GAMG
recommender. Changing the mesh *type* does.**

- **No change to the optimal configuration** from any of these, within the
  resolution of the measurements:
  - refinement (3 levels);
  - interior-point jitter;
  - Reynolds number ×2 and ×½;
  - mesh grading ×3 and ×⅓;
  - a potentialFoam initial field.
- **The optimal smoother family is set by geometry × mesh type.** On every
  structured pitzDaily mesh it is DIC. Meshed unstructured, the same geometry
  prefers the GaussSeidel family. On structured squareBend it is the GaussSeidel
  family.
- **What the perturbations do change is how large the speedup is:**
  - from 0.61× to 0.80× of the default's pressure-solve time across the
    pitzDaily variants;
  - from 0.86× to 0.67× across the squareBend refinement ladder.

  For a cost regressor that is some extra signal on the cost scale. For an
  argmin recommender it adds nothing.

**Recommendation for the data pipeline:**
- **Drop jitter.** It adds nothing, destabilises convergence unless the
  near-wall layers are frozen, and on tet meshes it re-rolls a pass/fail
  lottery.
- **Keep refinement only as an explicit cell-count axis.**
- **Spend the budget on different geometries and on re-meshing the same
  geometry with different mesh types** (structured, unstructured with prism
  layers, polyhedral, snappyHexMesh).

## The evidence

### 1. The winning smoother family is the robust signal (campaign data)

These are clean campaign runs: the measurements that pre-date the restart were
re-done. The family gaps are 0.1–0.4 of the default time, against 5–7%
single-run noise.

| mesh group | winning family | best DIC-family | best GS-family | top-5 configs |
|---|---|---|---|---|
| pitzDaily structured L0, L1 and all 8 L1 variants | **DIC** | 0.61–0.77 | 0.96–1.06 | all DIC |
| pitzDaily structured L2 (confirmed: DIC optimum, 0.72) | DIC, smaller gap | 0.77 | 0.81 | 4 DIC / 1 GS |
| pitzDaily unstructured L1, its jitter variants, L2 | **GaussSeidel** | 0.67–0.94 | 0.52–0.82 | 4–5 GS |
| squareBend structured L0, L1, L2 and jitter variants | **GaussSeidel** | 0.78–1.04 | 0.67–0.93 | 4–5 GS |
| squareBend tets L1 and jitter variants | GaussSeidel; one replicate DIC | 0.87–0.91 | 0.78–(fails) | mixed |

The pitzDaily row pair is the key one. **Same geometry, physics and resolution,
but the family flips from DIC to GaussSeidel** when the mesh goes from hex to
prisms with prism layers. Mesh type changes the answer; perturbations of one
mesh do not.

### 2. Confirmed optima: fresh runs, 3 repetitions, no selection bias

**Jitter, squareBend structured L1.** The base's optimum loses 0.000–0.014 on
the jittered meshes, never significant. Three of the four meshes pick the
**same** config: GaussSeidel, coarsest 185, no pre/post sweeps, 2 finest sweeps.

**Jitter and strategies, pitzDaily structured L1 (9 meshes).** Every confirmed
optimum is DIC with 0 pre-sweeps, 1 post-sweep and 1–3 finest sweeps.

| variant | confirmed best (rel ± SE) | loss of base optimum on it (± SE) |
|---|---|---|
| base | 0.633 ± 0.009 | – |
| jitter eps 0.1 | 0.690 ± 0.016 | +0.070 ± 0.020 (significant) |
| jitter eps 0.2, seed 1 / 2 | 0.670 / 0.737 | +0.039 / +0.024 (no) |
| Re ×½ / Re ×2 | 0.805 / 0.644 | +0.045 / +0.053 (no) |
| grading ×⅓ / ×3 | 0.626 / 0.612 | +0.083 / +0.036 (no) |
| potentialFoam initial field | 0.687 ± 0.037 | +0.024 (no) |

- They differ mainly in `nCellsInCoarsestLevel` (2–320), and the tied sets
  are large (7–18 configs). The landscape is flat along that parameter.
- **The base's optimum transfers to 7 of 8 variants within 2 SE.** The one
  significant case (jitter eps 0.1, +0.07) is no larger than the spread
  between the two same-magnitude jitter seeds.
- Panel rank correlation base vs variant: 0.95–0.99. The landscape shape is
  nearly unchanged.

**Refinement, squareBend structured L0 / L1 / L2 (14k / 47k / 112k).**
- Confirmed optima: L0 and L2 are the **same** config (GaussSeidel, coarsest
  185, finest 2); L1's is GaussSeidel-family and statistically tied.
- Transfers L0↔L2: loss 0.000. L1↔others: +0.087 ± 0.047 (not significant).
- **The size of the speedup grows with resolution: 0.86× → 0.79× → 0.67×.**
  That is a real size effect, but in magnitude, not in the choice of config.
  It supports feeding cell count to the model as an explicit scalar
  (CLAUDE.md §4.1), not using refinement to diversify optima.

**pitzDaily unstructured jitter.** All four meshes pick the GaussSeidel
family, with confirmed bests of 0.78–0.83. Loss transfers range from 0.02 to
0.15. The significant ones are comparable to the seed-to-seed spread, so there
is no systematic jitter effect.

**squareBend tets.** The optima are GaussSeidel-family and transfer between
base and eps 0.05 (loss 0.000). But **the base's optimum fails outright on the
second seed**; see finding 4.

**Refinement and mesh type, pitzDaily (confirmed).**

| mesh | confirmed optimum | rel ± SE |
|---|---|---|
| structured L0 (3k) | DIC, coarsest 84, post 1, finest 1 | 0.692 ± 0.004 |
| structured L1 (12k) | DIC, coarsest 189, post 1, finest 2 | 0.623 ± 0.018 |
| structured L2 (49k) | DIC, coarsest 2, post 1, finest 2 | 0.719 ± 0.049 |
| unstructured L1 (12k) | nonBlockingGaussSeidel, coarsest 2, no pre/post, finest 2 | 0.826 ± 0.004 |
| unstructured L2 (49k) | **same config** | 0.894 ± 0.001 |

- **Unstructured refinement does not move the optimum at all.** L1 and L2
  pick the identical config, and the transfer loss is 0.000 in both
  directions.
- **Structured refinement keeps the same family and sweep pattern.** Only
  `nCellsInCoarsestLevel` wanders, along a flat direction. Two of the six
  cross-level transfers are significant, at about +0.07, and they don't form
  a trend. This is small, at the edge of what this setup resolves.
- **Mesh type is the largest effect in the study.** The unstructured optimum
  loses **+0.25 to +0.36** on every structured level (SE 0.01–0.05). The
  structured optima lose +0.07 to +0.13 on the unstructured meshes in most
  cases.
- **The size of the speedup changes with resolution, in different directions
  by mesh type.** Unstructured pitzDaily goes from 0.83 to 0.89 (less to gain
  at L2); structured squareBend goes from 0.86 to 0.67 (more to gain). Cell
  count is a real input to the cost, not to the choice of config.

### 3. Measurement resolution: what this setup can and cannot see

- Up to 14 serial jobs ran concurrently, so **a single pressure-solve timing has
  ~5–7% noise** (1% on an idle machine). Every block is also normalised by one
  equally noisy default run.
- With 3 repetitions, a confirmed value carries **±4–5%**. Near-optimal configs
  differ by 2–10%, so **"which single config is best" is often unresolvable,
  while "which family / which region" is robust.**
- **Winner's curse.** A campaign's best is the minimum of ~90 noisy runs, so it
  is biased low. Judged on the same data, every base optimum looked 13–21% worse
  on every variant. Only the fresh confirmation runs remove that.
- If finer conclusions are needed, run the confirmation sets again on a quiet
  machine: a few P-cores, nothing else running, 5+ repetitions.

### 4. Side findings

- **Tet meshes sit on the edge of stability, and the GAMG setting decides which
  side.**
  - On one tet mesh a third of all configs diverge (SIGFPE).
  - Repeats on the same mesh always agree.
  - Across meshes differing by <0.1° of average non-orthogonality, only 9 of 37
    configs give the same pass/fail outcome.

  That label variation is noise, not learnable structure.
- **Coarse unstructured meshes don't converge.** Both L0 unstructured meshes
  stall, and the 113k tet mesh diverges where the prism layers end at the
  inlet. Refining an unstructured ladder downward is not free.
- **The potentialFoam initial field needed more SIMPLE iterations** than the
  uniform start (938 vs 794), and did not move the GAMG optimum. That is
  relevant to CLAUDE.md §4.6.
- **relTol, the most powerful single knob, was excluded on purpose.** Default
  plus relTol 0.3 alone reached 0.52×, beating every smoother choice. It needs
  an accuracy gate before it can be searched.

## How it was run

**Cases and settings.**
- pitzDaily (2D) and squareBend (3D), both steady `simpleFoam` k-ε. Settings are
  per geometry and identical for every mesh of that geometry:
  - pitzDaily: relaxation 0.7;
  - squareBend: relaxation 0.7 and 1 non-orthogonal corrector.

  Each was established on one case first (see `~/.claude/CFD.md`).
- Unstructured meshes get 3 prism layers, with the first layer matched to the
  structured wall cell.
- Jitter uses `minedge` scaling with 3 frozen near-wall layers.

**Meshes.**

| family | pitzDaily | squareBend |
|---|---|---|
| structured L0 / L1 / L2 | 3.1k / 12.2k / 48.9k hex | 14k / 47k / 112k hex |
| unstructured | L1 12.1k, L2 49.0k (prisms + hex layers); L0 dropped | L1 47.4k tets + prisms; L0 and L2 dropped |
| jitter (L1) | struct and unstruct: eps 0.1, 0.2, 0.2 (2nd seed) | struct: 0.1, 0.2, 0.2 (2nd seed); tets: 0.05 ×2 |
| strategies (struct L1) | grading ×3 / ×⅓, Re ×2 / ×½, potentialFoam init | – |

**Search.**
- Ax, after `JanisGeise/BayesOpt_solverSettings`: 10 Sobol trials, then
  BO_MIXED, over its 6-parameter space (smoother, pre/post/finest sweeps,
  nCellsInCoarsestLevel, interpolateCorrection).
- relTol is excluded. Objective: total pressure-solve time to `residualControl`
  convergence.
- Per mesh: anchors, a noise floor, a common 20-config panel, 10 Sobol + 50 BO
  trials (pitzDaily L2: 25).
- Everything is serial, with no domain decomposition. squareBend runs on
  P-cores and pitzDaily on E-cores.

**Confirmation (`confirm.py`).** For each group of compared meshes:
- the candidates are the top 3 configs of every member, plus the default;
- each candidate is re-run 3 times on every member, in shuffled order;
- each block of runs is normalised by its own default.

## What went wrong overnight, and how it was handled

All of it is timestamped in `logs/notes.txt`.

1. **Unstructured and jittered meshes didn't converge on the tutorial
   settings.**
   - Fixed with prism layers (your call) plus relaxation 0.7, and for 3D tets
     one non-orthogonal corrector.
   - Jitter now freezes the near-wall layers.
   - Three coarse or very fine unstructured meshes were dropped after
     single-case diagnosis.
2. **Ax drivers stole CPU from other cores' solvers for the first ~90 min**
   (unpinned, multi-threaded PyTorch). After pinning, 52 threads on one core
   made each BO step take 4–20 min.
   - Fix: pinned and single-threaded, campaigns resumed from their saved runs.
   - Every config measured in that window was re-measured, and the original
     rows are ignored.
3. **Two of my analysis bugs, both found by checking internal consistency:**
   - Regret normalised by the available speedup, plus selection on noisy data
     (winner's curse). This is why the confirmation stage exists.
   - A second confirmation pass ran without its own default runs. It made two
     algorithms that are identical in serial (GaussSeidel and
     nonBlockingGaussSeidel) differ by 26%. Fixed, and 7 meshes re-measured.
4. **A scheduler restart launched duplicate pitzDaily L2 campaigns.** They were
   stopped within 2 minutes, before they wrote a row.
5. **pitzDaily L2 BO budget cut from 50 to 25 trials** so the ladder could
   finish this morning.

## Suggested next steps

1. **Data generation:** different geometries, and different meshers on the
   same geometry. Drop jitter. Keep refinement only to cover cell count.
2. **Labels need a quiet machine.** Timing labels collected under heavy
   contention resolve families but not individual configs. Either measure on
   dedicated cores with few concurrent jobs, or accept family-level labels.
3. **relTol, with an accuracy gate**, is the largest single lever left on the
   table.
4. **The GNN encoder needs to see mesh type, not just mesh statistics.** The
   strongest signal in this study is structured vs unstructured on one
   geometry. Degree distribution, cell-type mix and face-area weights belong in
   the input; this is the Test 1 → feature link from the plan.
