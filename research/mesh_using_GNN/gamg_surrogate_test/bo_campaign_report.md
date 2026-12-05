# BO campaign report: 618-solve dataset across 3 geometries

**Status: campaign complete.** This is the first real `(case, config, cost)`
dataset for the cost regressor (`cost_regressor_design.md`). Consolidates
the design decisions, the run, the results, and what they mean for next
steps — written as the durable record to pick up from after a context
reset.

## Why BO, and why TPE (recap)

Argued out in discussion, then implemented in `bo_campaign.py` (full
rationale in that file's docstring — read it before touching the campaign
code):

- A hand-picked grid concentrated on the regions that won in earlier
  sweeps (`geom_variation_report.md`: DIC-family on 2D, GaussSeidel-family
  on 3D) would be **fitted to the cases already seen**, with no way to
  detect a new geometry's competitive region sitting outside that grid.
- BO does not have that failure mode: pointed at a new case it finds that
  case's own region. Demonstrated concretely during smoke-testing: BO found
  `FDIC` (never in any hand-picked menu) scoring better than every
  hand-picked config on pitzDaily.
- The GAMG space is heavily categorical (`smoother` 5 values,
  `agglomerator` 2, 2 booleans), where a vanilla GP degrades toward random
  search. Optuna's **TPE** sampler (tree-structured, handles mixed
  categorical/integer spaces natively) was used instead — this was the
  actual resolution to the "categorical BO is weak" concern, not abandoning
  BO.
- `n_startup_trials=40` (of 200): broad random coverage before TPE starts
  concentrating, since bad configs are wanted for regressor training, not
  just the optimum.
- `group=True` (experimental in Optuna): lets TPE model interactions
  **across** categorical parameters — specifically the
  smoother x coarsest-level interaction that turned out to matter (see
  below).

## Design details worth remembering

- **Anchor set**: 6 fixed configs (default + 5 spanning) run on every case
  BEFORE BO, so the default-config denominator and majority-baseline
  configs are always available despite BO's ragged per-case coverage.
- **Target**: relative isolated pressure-solve time,
  `p_solve_time / default_p_solve_time`, via OpenFOAM's built-in
  `profiling` block (`fvMatrix::solve.p`) — NOT total wall-clock and NOT
  iteration count. Both were shown to mislead in earlier reports
  (`scale_invariance_report.md`: iterations can disagree with time by up to
  2.4x due to per-iteration cost differences between smoothers).
- **Failure handling**: a failed/diverged trial gets a fixed
  `rel_cost = 10.0` penalty rather than being dropped, so TPE learns to
  avoid that region while the row still exists in the dataset, correctly
  marked `ok=False`.
- **tolerance/relTol NOT searched**: fixed at the OpenFOAM defaults
  (1e-6, 0.1) for every config, so costs stay comparable (a looser
  tolerance would be "faster" only because it solves a different problem).

## The run

3 cases, run in **parallel** (2 dedicated cores each), on an **idle
machine** (load average 0.72 before starting — required, since the
objective is wall-clock time):

| case | cells | dimensionality |
|---|---|---|
| pitzDaily | 12,225 | 2D |
| backwardFacingStep2D | 20,540 | 2D |
| squareBend | 112,000 | 3D |

206 rows per case (6 anchors + 200 BO trials) = **618 total rows**.

### A real bug hit and fixed mid-setup

First launch attempt: all three campaigns shared one `work_root`
(`/tmp/accelfoam_bo`), so running them in parallel had them delete and
overwrite each other's working directories. 2 of 3 crashed instantly
(`Directory not empty`, then `FileNotFoundError` on `system/fvSolution`).
Fixed by making `work_root` unique per case name AND per process id by
default (`bo_campaign.py`'s `run_campaign`), verified with a deliberate
parallel-collision smoke test using two cases that are both literally named
`case` before launching the real run.

### A signal-kill logging gap found during the run (not yet applied retroactively)

Mid-campaign, `backwardFacingStep2D` trial 0 died with `returncode=-8`
(SIGFPE — OpenFOAM's own `trapFpe` catching a genuine numerical blow-up in
`symGaussSeidel` + `nCellsInCoarsestLevel=267`). The row was correctly
marked `ok=False` and penalized, but `error` was left `None`, giving no clue
what happened. Fixed in `run_case.py` (negative returncodes now decoded to
a signal name), but **the fix was not retroactively applied** — restarting
would have discarded ~107 already-good solves for a labeling-only fix. All
6 SIGFPE failures in this dataset therefore show `error: None`; the fix
takes effect on the *next* campaign.

## Results

| case | best smoother | agglomerator | coarsest | pre/post/fin sweeps | merge | best rel cost | speedup |
|---|---|---|---|---|---|---|---|
| pitzDaily (2D) | `DIC` | faceAreaPair | 20 | 0/1/1 | 2 | **0.588** | 41% |
| backwardFacingStep2D (2D) | `DIC` | algebraicPair | 3 | 0/2/2 | 2 | **0.190** | 81% |
| squareBend (3D) | `symGaussSeidel` | faceAreaPair | 52 | 0/1/1 | 2 | **0.672** | 33% |

Failure counts: pitzDaily 0/206, backwardFacingStep2D 6/206 (all SIGFPE, see
above), squareBend 0/206.

### Distribution of BO-explored costs (context for how much of the space is competitive)

| case | min | p25 | median | p75 | max |
|---|---|---|---|---|---|
| pitzDaily | 0.588 | 0.609 | 0.664 | 1.120 | 2.777 |
| backwardFacingStep2D | 0.190 | 0.197 | 0.222 | 0.365 | 2.604 |
| squareBend | 0.672 | 0.719 | 0.823 | 1.003 | 5.192 |

Reading this: backwardFacingStep2D's search was tightly concentrated near
its optimum (p25 barely above the min), meaning TPE found and exploited a
strong basin quickly. pitzDaily and squareBend show a wider spread — more
of the 200 trials went to genuinely mediocre or bad configs, which is
useful **training signal** for the regressor (it needs contrast, not just
winners) even though it means less exploitation of the best region.

## What this confirms

**Case-specific structure is real and substantial** — this is the premise
check the whole project rests on, and it holds:

- **squareBend (3D) independently converges to a different smoother family**
  (`symGaussSeidel`) than both 2D cases (`DIC`), via a properly-searched
  200-trial BO run, not just the hand-picked anchors used in
  `geom_variation_report.md`. That report's finding was not an artifact of
  which configs happened to be in the hand-picked menu.
- **Even within the shared "DIC wins" pattern, the two 2D cases pick
  materially different parameters** — coarsest level 20 vs 3, `faceAreaPair`
  vs `algebraicPair`. So the signal is not merely "2D vs 3D, pick smoother
  X" — there is finer-grained, genuinely per-case tuning happening.
- **All three cases get substantial speedups** (33-81%) once BO searches
  properly, which **revises** `geom_variation_report.md`'s framing. That
  report found `DIC` actively *worse* than default on squareBend (up to
  1.95x) using only 8-10 hand-picked configs, and read this as evidence the
  config ranking "flips" across geometry. The fuller picture: squareBend
  isn't resistant to speedup, it simply doesn't respond well to the
  DIC-family configs that happened to be tested — its own optimum
  (`symGaussSeidel`, 33% faster) was outside that earlier menu entirely.
  This is exactly the failure mode BO was chosen to avoid, now observed
  directly rather than argued abstractly.

**Consequence for the regressor's viability**: with a 41-81% speedup
available across three quite different problems via case-specific
configuration, and the winning configuration genuinely differing between
cases, there is real value for a model to capture that a single fixed
recommendation cannot. This is the strongest evidence yet for the project
premise (stronger than `scale_invariance_report.md`'s same-geometry finding,
consistent with `geom_variation_report.md`'s hypothesis that geometry, not
size, is where the signal lives).

## Caveats

- **Three cases is still a small sample.** The 2D-vs-3D split has exactly
  one 3D representative. Whether `symGaussSeidel`-for-3D generalizes or is
  specific to squareBend's near-orthogonal structured-hex geometry is
  untested.
- **`interpolateCorrection=True` appears in backwardFacingStep2D's winner**
  but not the other two — worth checking whether this is a robust effect or
  incidental to one good trial.
- **The 6 SIGFPE failures cluster on `algebraicPair` + very low
  `nCellsInCoarsestLevel` (3-6)** — 5 of 6 failures share this pattern. Not
  yet confirmed as causal (could be coincidental at n=6), but a plausible
  candidate for a documented "avoid this corner" rule if it recurs in future
  campaigns.
- **Real per-solve costs, useful for future campaign sizing**: pitzDaily
  ~0.4-0.9s/trial, backwardFacingStep2D ~3-15s/trial (with some outliers up
  to ~39s for the FAILURE_PENALTY-triggering slow trials), squareBend
  ~3-19s/trial. All three campaigns finished within a few hours running
  concurrently on 2 cores each.

## Data location and format

- `results/bo_pitzDaily.jsonl`, `results/bo_backwardFacingStep2D.jsonl`,
  `results/bo_squareBend.jsonl` — 206 rows each, one JSON object per line,
  fields per `RunResult` in `run_case.py` (includes `config`, `p_solve_time`,
  `ok`, `base_case`/`variant_axis`/`variant_param` provenance, `phase`
  ["anchor"|"bo"], `trial_number`).
- Each row's `case` is the OpenFOAM working directory; `base_case` (from
  `case_provenance.py`) is the correct train/test grouping key — use that,
  not `case` or `case_name`, to avoid leakage.

## Next steps

1. **Build the graph + scalar feature extraction pipeline** from these
   cases' dumped matrices (`parse_pmatrix.py`, `parse_case_bc.py`,
   `parse_case_scalars.py` already exist and are tested) into a training
   dataset joined against these 618 `(config, cost)` rows.
2. **A 4th+ case, ideally a second 3D one**, to test whether the
   2D-vs-3D split is real or specific to squareBend.
3. **GNN encoder + regressor head** (`cost_regressor_design.md`) — nothing
   built yet on the model side; all work through this report is data
   pipeline.
4. Consider re-running a small campaign with the signal-kill logging fix
   active, so future failure rows are self-explanatory without needing this
   report's cross-reference.
