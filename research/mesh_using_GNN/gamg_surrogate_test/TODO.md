# TODO — pick up here after a context reset

Read `model_report.md` first for what was just finished and why. This
file is the task list only; the reasoning lives in the dated reports.

## A deployable checkpoint now exists

`scripts/train_deployable.py` trains ONE model on all 3 cases (no
held-out case — nothing to hold out yet) and saves it; `scripts/predict.py`
loads it and scores GAMG configs for a case. Checkpoint: `deploy/model.pt`.

**This is a stopgap, not a result.** Per the user: the training process
itself will change later ("we will change the entire training process and
streamline things later") — this just makes *a* model loadable today,
reusing train.py's architecture/hyperparameters unchanged. Its accuracy on
anything other than the 3 training cases is unvalidated; the
leave-one-case-out numbers in `model_report.md` are the only evidence of
how a model like this generalizes, and that's n=3. Re-train this checkpoint
(same command) whenever the dataset or architecture changes — it is not
kept in sync automatically.

## Immediate next step

**Get a second 3D base case.** `model_report.md`'s ablation cannot tell
"the matrix helped" from "the `is_3d` bit helped" with only one 3D case
(squareBend) — this is the single highest-value thing to do next, and it
was already TODO.md's oldest open item before the model existed. Needs
either binary-polyMesh support in the parsers (most 3D tutorials ship
binary by default — see "Known gaps" below) or another ASCII-forceable 3D
case. Ask before running anything (mesh build + a `-dumpPMatrix` run per
candidate case).

Everything in the list below this point is now **done**:

- ~~Build the training dataset~~ — `build_dataset.py`, all 618 rows joined,
  0 dropped. The backwardFacingStep2D matrix dump (the "missing piece"
  below) was run with the user's go-ahead; see `model_report.md` §1.
- ~~GNN encoder + regressor head~~ — `model.py` + `train.py`, hand-rolled
  (no PyG) edge-conditioned GNN, trained leave-one-case-out with the
  graph/scalars/both ablation. First result: **squareBend, the case where
  the fixed-config baseline captures only 8% of available speedup, goes to
  96% captured with the regressor.** Zero `CLAUDE.md` §3.1 floor
  violations across all 9 (case × variant) evaluation cells. Full numbers
  and caveats (n=3 cases, squareBend's low Spearman) in `model_report.md`.

## After the second 3D case

- Re-run `train.py`'s ablation with 4 cases (3 train / 1 held-out per
  fold) and see whether graph-only still matches both-paths, or whether it
  was riding `is_3d` alone.
- Fix the Reynolds-number placeholder in `build_dataset.py`
  (`_length_scale` currently returns `L=1.0`, not the inlet hydraulic
  diameter `input_map.md` specifies) — flagged via `l_scale_source:
  "unit_placeholder"` in the dataset manifest, harmless at n=3 cases but
  will confound the scalar path once cases have a real spread in L.
- Consider whether uncertainty (ensemble / MC-dropout) is worth adding now
  that a point-prediction baseline exists to compare against — this was
  `cost_regressor_design.md`'s "open question", still open.

## Listwise ranking objective (agreed 2026-10-04, not built)

Design: `cost_regressor_design.md`, "Training objective: listwise ranking".
Same network, same features, same config encoding. Only the loss and the
inference output change.

- `train.py`: add a `--loss ranking` option. Per case, take the softmax of the
  model's scores over that case's trials and match it with cross-entropy to
  `p ∝ exp(−log(rel_cost)/τ)`. Failed rows keep their penalty cost. Keep the
  current squared-error loss as the default for comparison.
- Choose τ on the leave-one-case-out split. Start where configs within ~2–5%
  of each other share mass (τ ≈ 0.2 gives 0.917 / 1.000 a 1.5 : 1 split).
- Evaluate both losses on the same folds: share of the confirmed optimum's
  speedup captured, whether the pick lands in the confirmed tied set, and
  Spearman ρ per held-out case.
- `predict.py`: recommend the top score. Report softmax probabilities over
  a balanced candidate set (the same grid of the other knobs for every
  smoother), plus per-parameter sums. Keep the §3.1 floor as a score
  comparison against the default on the same case.
- More cases help this as much as the regressor: the family and BC studies
  (`../family_study/`, `../bc_study/`) add labelled cases once their
  campaigns are confirmed.

## Before generating data on more than one machine

**Read `cost_regressor_design.md`'s "The label" section, "What it does NOT
normalize out" (added 2026-09-19).** `rel_cost` cancels a machine's uniform
speed/load factor but not a RANKING change across machines (cache/memory
bandwidth can make one smoother relatively faster on one machine and not
another). Safe to switch machines between cases; not safe to switch
machines between configs within one case. No `machine_id` field exists yet
in `RunResult` (`run_case.py`) — add one before this becomes relevant, so
it's auditable rather than assumed. Parallelism raises the same question
sharper (interconnect/decomposition become part of "faster") — deliberately
not scoped out here; revisit when parallel runs are on the table.

## Known gaps / unfinished threads (not blocking, but real)

- **The inference candidate menu covers 50 of ~18,000 discrete configs.**
  `predict.py::menu_configs()` enumerates smoother x agglomerator x
  nCellsInCoarsestLevel and freezes the other six knobs at defaults — but BO
  *did* explore all six during training (nPostSweeps across 5 values,
  nCellsInCoarsestLevel across 168). So the menu is more conservative than
  `cost_regressor_design.md`'s own mitigation-1 rationale requires: those
  knobs are inside the training distribution, not extrapolation risk. The
  menu is small because it is standing in for the *missing* mitigation 2
  (uncertainty). Widen it once a pessimistic bound exists, not before.
- **`simpleFoamDump` needs `-dumpPMatrix`.** Without the flag it is plain
  `simpleFoam` and runs the case to completion. Cost a confusing 81-second
  "half-second dump" when the harness first called it; the tool now passes
  the flag and caps the call at 120s as a backstop.

- **Binary polyMesh not supported.** Parsers assume ASCII. 3D tutorial
  cases lean binary by default (hit repeatedly while hunting for 3D cases —
  see `step0_report.md` "Outstanding items"). Worked around with `sed
  writeFormat ascii` each time; not fixed properly.
- **`0.orig/` vs `0/` handled in `run_case.py` only.** Several tutorials
  need this restore step; `run_case.py` does it automatically, but the
  standalone parser scripts (`parse_case_bc.py` etc.) do not — would break
  if run directly on such a case without a prior `run_case` call.
- **airFoil2D unsupported**: ships `polyMesh.orig` instead of a
  `blockMeshDict`, so `refine_mesh.py`/`grade_mesh.py` can't touch it.
- **pipeCyclic unsupported**: normal workflow needs `topoSet` +
  `refineHexMesh`, skipped when it was tried; also has cyclic patches not
  tested against `parse_case_bc.py`.
- **Only one 3D case tested (squareBend).** The 2D-vs-3D split
  (`DIC` wins 2D, `symGaussSeidel` wins 3D) rests on n=1 for the 3D side.
  A second 3D case (once binary-mesh support exists, or another
  ASCII-forceable one is found) would tell us whether this is a real split
  or squareBend-specific.
- **Signal-kill logging fix not retroactively applied.** `run_case.py` now
  decodes negative returncodes to a signal name, but the 6 SIGFPE failures
  in the existing BO dataset still show `error: None` (fix landed mid-run;
  restarting would have thrown away ~107 good solves). Fine as-is, just
  means don't be confused by `error: None` on old `ok:false` rows — cross-
  reference `bo_campaign_report.md`.
- **`eps` calibration sweep for jitter never done.** `jitter_mesh.py` is
  built and unit-tested but the "what eps range is realistic vs pathological"
  question (see `distortion.md`) was never answered empirically — got
  superseded by the BO-campaign work before it was needed.
- **Pure-geometric-Laplacian comparison never done.** Step 0 planned
  comparing the dumped matrix against a hand-computed `|Sf|/|d|` Laplacian
  to quantify what the real matrix adds over geometry alone — never run
  (superseded by the `alpha`-is-BC-adjacency finding, which answered the
  more important version of this question).

## Environment notes for next session

- `.venv/` at repo root now has `optuna` (5.0.0) and `torch` (2.14.0+cpu,
  ~800MB). No PyG — message passing is hand-rolled scatter-add in
  `model.py`, deliberately, to avoid a heavy fragile dependency at this
  scale (<=112k nodes, 3 graphs). System Python is PEP 668 protected —
  always install into `.venv/`, never `--break-system-packages`.
- Disk was at 88% full / 13 GB free before the torch install; check
  `df -h /home/tanuj` again before installing anything else sizeable.
- Training cost: ~0.68s/epoch when squareBend (112k nodes) is in the
  training set, ~0.03s/epoch otherwise — full-graph message passing, no
  batching/sampling. 300 epochs x 2 seeds x 3 held-out cases x 3 ablation
  variants took ~28 min uncontended on 6 cores. A first attempt at 600
  epochs x 3 seeds was killed after running long uninstrumented (no
  incremental output) -- time a single fold before scaling epochs/seeds
  up again.
- `.gitignore` excludes `.venv/`, `research/mesh_using_GNN/gamg_surrogate_test/data/`
  (regenerable OpenFOAM case dirs), and build/run artifacts. `results/*.jsonl`
  (the actual findings) and all `*.md`/`scripts/*.py` are NOT ignored —
  those are the durable record and should get committed at some point (ask
  first; nothing has been committed from this folder yet as of this note).
- Resource discipline established with the user: ask before any real solver
  run; mesh-only utilities (`blockMesh`/`checkMesh`, sub-second) have been
  fine without asking; always cap cores explicitly (`taskset`) rather than
  assume the machine is free — the user's load varies and BO/timing runs
  specifically need an idle machine to be meaningful.

## Where things stand on the big picture

This whole `gamg_surrogate_test/` effort is a **mechanism test**, not
production AccelFOAM (see `README.md`'s top banner). The open question the
whole test exists to answer — "can a GNN cost regressor actually learn and
predict this, well enough to beat naive baselines?" — has a first,
positive but not-yet-conclusive answer: yes, on the case (squareBend) where
the fixed-config baseline fails worst (8% -> 96% captured speedup), with
zero §3.1 floor violations. See `model_report.md` for the full numbers and
the n=3-cases caveat that keeps this provisional. The second-3D-case item
above is what would turn "provisional" into "conclusive".
