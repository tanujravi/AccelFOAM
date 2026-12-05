# Model report: dataset assembly, baselines, and first GNN cost-regressor run

**Status: mechanism test's headline question has a first answer.** This
consolidates everything since `bo_campaign_report.md`: the graph/scalar
join TODO.md called "the missing piece", the fixed-config baseline the
model has to beat, and the first trained cost regressor with a
leave-one-case-out ablation.

## 1. Dataset assembly

`build_dataset.py` joins the 618-row BO campaign (`bo_campaign_report.md`)
against per-case graphs. Confirms TODO.md's plan: the matrix is a property
of the case, not of (case, config), since it's dumped at t=0 before any
solve — so one dump per base case joins to all 206 of that case's rows.

**backwardFacingStep2D had no matrix dump** (TODO.md's "missing piece").
Ran one `simpleFoamDump -dumpPMatrix` (1 core, ~0.5s, exits before solving
— same category as the pitzDaily/squareBend dumps already in the repo, not
a timing run) after confirming with the user that this is a genuinely
different thing from the OpenFOAM-profiling cost measurement already in
`run_case.py`. Result matches the campaign's own `n_cells` exactly
(20,540) and parses cleanly.

All 618 rows now join successfully, 0 dropped. The recomputed
default-denominator `rel_cost` min/median/max reproduces
`bo_campaign_report.md`'s table exactly (0.588 / 0.190 / 0.672 minimums),
an independent check that the join is correct.

Output: `data/dataset/graph_<case>.npz` (node/edge features, per
`input_map.md`'s contract) + `data/dataset/rows.jsonl` (618 rows: config
vector, `rel_cost`, `log_rel_cost`, provenance) + `manifest.json`.

**One placeholder worth flagging**: Reynolds number uses `L=1.0` rather
than the inlet hydraulic diameter `4A/P` that `input_map.md` specifies —
`parse_case_scalars.py` deliberately left that geometry computation
unimplemented rather than risk a silently wrong value. Every row records
`l_scale_source: "unit_placeholder"` so this is identifiable rather than
silently baked into any downstream result. Consequence: `log(Re)` is
currently collinear with `log(u_ref)`, not independent of it.

## 2. Baselines (`baselines.py`) — the bar to beat

Leave-one-case-out: pick the best config from the training cases, apply it
blind to the held-out case, measure `captured_fraction` = fraction of the
available speedup (default → oracle) captured.

| held-out case | oracle | shared-menu (43 configs, no imputation) cap% |
|---|---|---|
| backwardFacingStep2D | 0.190 | 90.7% |
| pitzDaily | 0.588 | 84.0% |
| **squareBend** | 0.672 | **8.2%** |

**The fixed baseline is strong on 2D but collapses on 3D.** Both 2D cases
favor `DIC`-family smoothers; squareBend's own optimum is `symGaussSeidel`
(confirming `bo_campaign_report.md`'s 2D/3D split, now quantified as a
recommender failure rather than just an observed pattern). Recommending
the 2D-trained config on squareBend captures essentially nothing (8%) —
this is the gap a per-case model has to close to be worth anything.

## 3. Model (`model.py`, `train.py`)

Hand-rolled (no PyTorch Geometric) edge-conditioned GNN — message
`MLP([h_j, A_ij])`, degree-normalized aggregation, residual layers,
mean+max pooling — merged with an MLP scalar path (log Re, log nu, is_3d,
log nCells) and an MLP config path (one-hot smoother/agglomerator + scaled
integer knobs), predicting `log(rel_cost)`. Rationale for each choice is in
the module docstring; the edge-conditioning choice specifically follows
`step0_report.md`'s finding that `alpha` is BC-adjacency, not conditioning
— the real conditioning signal is in the edge feature `A_ij`, which a plain
GCN would ignore.

Trained leave-one-case-out (2 train cases per fold), 3-way ablation
(both-paths / scalars-only / graph-only), 300 epochs, 2 seeds, full-batch
Adam. Recommendation = argmin over the held-out case's **measured**
configs (mitigation 1 of `cost_regressor_design.md`'s argmin-exploit
list), with a `CLAUDE.md` §3.1 floor: fall back to the default if the
model's own prediction doesn't favor the pick over the default.

### Results

| held-out case | oracle | both cap% | scalars-only cap% | graph-only cap% | spearman (both) |
|---|---|---|---|---|---|
| backwardFacingStep2D | 0.190 | 98.9% | 98.9% | 94.1% | 0.83 |
| pitzDaily | 0.588 | 77.2% | 88.6% | 86.2% | 0.86 |
| **squareBend** | 0.672 | **95.6%** | 85.6% | 95.6% | 0.53 |

**Zero floor violations** across all 9 (case × variant) cells — the §3.1
guarantee held throughout, including on squareBend where an early smoke-run
(20 epochs, underfit) did floor-violate. That earlier failure is worth
recording precisely because it's the mechanism `cost_regressor_design.md`
warned about ("argmin exploits the model's own errors") appearing exactly
as predicted, and it went away with proper training, not by patching the
floor rule itself.

### The headline number

**squareBend: 8.2% → 95.6%.** On the one case where a fixed configuration
fails outright, the regressor (both-paths and graph-only) captures nearly
all the available speedup. This is the clean version of the result the
whole mechanism test exists to find — a per-case model succeeding
specifically where "always recommend the best-known config" fails.

### What the ablation says, and its limit

Graph-only matches or beats both-paths on 2 of 3 held-out cases (including
squareBend), and scalars-only is competitive everywhere except pitzDaily
underperforming both/graph. No configuration is uniformly worst, so this
run does not show the matrix contributing nothing (the failure mode
README.md's ablation exists to catch) — but it also doesn't cleanly show
the matrix earning its place over the 4 scalars, since `is_3d` alone likely
explains most of squareBend's win for scalars-only too.

**This has to be read at n=3 base cases.** The graph path has exactly 3
distinct graphs to have learned from; on squareBend's fold it trains on 2.
Squareβend's `spearman` (0.42–0.57 across all variants, well below the
0.8+ seen on the 2D cases) is the honest tell: the model isn't ranking
squareBend's configs well in detail, it's getting the **coarse** call
(smoother family) right, which is enough to win `captured_fraction` on
this case's config distribution but is a much weaker claim than the 2D
cases' numbers suggest. Nothing here should be read as "the matrix works"
versus "is_3d works" — that requires more than one 3D case, which is
exactly `TODO.md`'s pre-existing open item.

## 4. What this changes about next steps

- **The core mechanism-test question has a first positive answer**: yes,
  a regressor over this input beats the fixed-config baseline, on the case
  where the baseline fails worst. Worth taking seriously, not yet
  conclusive — see the n=3 caveat above.
- **TODO.md's "second 3D case" item is now the single highest-value next
  step**, more than before this run: it is the only way to tell whether
  squareBend's win reflects `is_3d` (1 bit, easy to fit on n=3) or the
  matrix's actual conditioning structure. Everything in this report's
  ablation section is provisional until that exists.
- The Reynolds-number placeholder (`L=1.0`) should be fixed before scaling
  the case count — with 1 point per case it doesn't matter yet, but it
  will confound the scalar path once cases with a real geometric spread in
  hydraulic diameter are added.
- Consider whether `captured_fraction`'s denominator (available speedup) is
  the fairest single number to headline — squareBend's is small (33%
  speedup, per `bo_campaign_report.md`) so a wide swing in absolute
  `rel_cost` moves `captured_fraction` a lot. `recommended_rel_cost` is in
  the raw JSON (`results/model_eval.json`) for anyone who wants to check
  the absolute numbers directly.

## Files added this session

- `scripts/build_dataset.py`, `scripts/baselines.py`, `scripts/model.py`,
  `scripts/train.py`
- `data/dataset/` (gitignored, regenerable via `build_dataset.py`)
- `data/geom_backwardFacingStep2D/pMatrixDump/` + `log.dumpPMatrix` (the one
  new matrix dump)
- `results/baselines.json`, `results/model_eval.json`
- `.venv/` now also has `torch` (CPU wheel, ~800MB) alongside `optuna`
