# Cost regressor design (supersedes the classifier framing)

**Status: design decision taken, not yet implemented.** This supersedes the
classifier architecture described in `README.md` and in the original plan.
The classifier is not discarded — it remains reachable from the regressor at
any time (see "Regressor → classifier" below) — but it is no longer the
thing being built first.

## Why the classifier framing broke

The classifier design made the GAMG configuration the **output index**:
`case → argmax over a fixed menu`. That correctly solved an earlier
problem (cost depends on the config, so "predict cost from the case alone"
is ill-posed — see `README.md`). But walking through what a single case's
data actually produces exposed a fatal data-efficiency problem.

Consider a BO campaign on pitzDaily: 200 trials, each one a real
`simpleFoam` solve, each recording `(config, cost)`:

| trial | smoother | nCellsInCoarsest | nPostSweeps | agglomerator | time |
|---|---|---|---|---|---|
| 1 | GaussSeidel | 10 | 2 | faceAreaPair | 14.2s |
| 2 | DIC | 50 | 1 | faceAreaPair | 11.8s |
| … | … | … | … | … | … |
| 200 | DICGaussSeidel | 200 | 2 | faceAreaPair | 9.4s |

For a **classifier**, this entire campaign collapses to **one training
example**:

```
(pitzDaily matrix graph, label = "DICGaussSeidel/200 is best")
```

200 solves → 1 training row. The other 199 trials describe pitzDaily's cost
*landscape*, which tells the classifier nothing, because a classifier can
only learn what distinguishes one case from another, and here the case is
frozen while only the config varies. A network cannot learn a mapping from
one input/output pair.

This is structurally the same objection that killed the original
"predict iteration count from the mesh" target (see `README.md`): there, the
target depended on `x` while only `c` was given; here, the data varies `x`
while the label needs variation in `c`.

## The design: a cost regressor

Move the configuration from the output to the **input**:

```
   matrix graph  --GNN-->  embedding  ---+
   physics scalars (log Re, log nu, …) --+--> MLP --> predicted cost
   GAMG config x (smoother, nCells, …) --+
```

Now every BO trial is its own training row:

```
(pitzDaily graph, Re, DICGaussSeidel, 200, 2, faceAreaPair)  ->  9.4s
(pitzDaily graph, Re, GaussSeidel,    10,  2, faceAreaPair)  -> 14.2s
(pitzDaily graph, Re, FDIC,           10,  3, algebraicPair) -> 16.1s
```

200 trials on one case → **200 training rows**, not 1. Same compute, ~200x
the training signal.

### Why this should also transfer better

- The classifier must learn a **discontinuous** map (`case → argmax`): a
  small change in the case can flip the argmax entirely.
- The regressor learns a **smooth** function of case *and* config. Smooth
  targets are easier to fit, need less data, and degrade more gracefully
  out of distribution.
- Critically, the regressor learns **structure in the configuration space**
  ("more post-sweeps costs more"; "DIC-family smoothers help on stiff
  matrices"). That structure is shared across cases, so it transfers in a
  way "case A → config #7" never can.

### Two problems it also fixes

- **No fixed menu.** Continuous knobs (`nCellsInCoarsestLevel`, sweep
  counts) enter as real numbers, so the model can score configurations that
  never appeared in training. This removes `CLAUDE.md` §7's objection to the
  classifier — *"welding representation to decision cannot transfer to
  decisions it was not trained on"*.
- **Back in line with `CLAUDE.md` §7.** §7 specifies a GNN embedding feeding
  a surrogate over the joint `(c, x)` space. The regressor *is* that design,
  with a neural surrogate in place of a GP. The classifier was the
  deliberate deviation; this returns to the documented architecture, arrived
  at independently from the data-efficiency argument rather than taken on
  faith.

## Inference: the part that needs care

The model predicts `cost(case, config)`, but a user wants the best config.
So inference is an optimization **over the model**:

```
for each candidate config x:
    c_hat = model(case, x)
recommend argmin c_hat
```

(With the planned ranking objective, below, the model outputs a score
rather than a cost, and inference recommends the highest score. It also
reports softmax probabilities over the candidates. Everything in this
section, including the exploit danger and its mitigations, applies to
either form.)

### Does this violate §3?

No, but it must be argued rather than assumed, because it *looks* like
search. §3 forbids "iterative trial-and-error over configurations" where
each trial costs a solve. Evaluating the network a few hundred times costs
milliseconds and runs no CFD at all — bounded, known cost, no solver
involvement. That is the same category as "computing the GNN embedding",
which §3 already permits. **This should be written into §3 explicitly** so
a future reader does not have to re-derive it.

### The real danger: argmin exploits the model's own errors

This is the classic failure mode of optimizing against a learned surrogate.
`argmin` will actively seek out the configuration where the model is most
*wrongly optimistic* — e.g. a sparse corner of parameter space with a
spuriously low prediction. A fixed-menu classifier structurally cannot do
this, since it can only choose options that were actually measured. The
regressor can, and will.

Mitigations, in descending order of how much they can be relied on:

1. **Restrict the argmin to a sane candidate set** — configurations seen in
   training plus modest interpolations, not the whole parameter space. Keeps
   most of the flexibility, removes the far-extrapolation corners. Cheap and
   effective; should be the default.
2. **Predict uncertainty and minimize a pessimistic bound** (`mean + λ·std`)
   rather than the mean — via an ensemble, MC-dropout, or quantile
   regression. This is the standard model-based-optimization fix, and it
   does double duty: the same uncertainty **is** `CLAUDE.md` §3.1's
   abstention signal (high uncertainty everywhere → recommend the default).
3. **Never recommend a config predicted worse than the OpenFOAM default**
   (§3.1). Trivial to implement, and makes the floor structural rather than
   a matter of model quality.

### How the argmin is actually searched, and why that does not scale

**Current state: there is no search.** `predict.py::menu_configs()` enumerates
an exhaustive cross-product over three dimensions — 5 smoothers x 2
agglomerators x 5 `nCellsInCoarsestLevel` — and pins the other six knobs at
their OpenFOAM defaults. 50 configs, one batched forward pass, `argsort`.

That is 50 of **~18,000** discrete configurations. And the six frozen knobs are
ones BO *did* explore while generating labels:

| knob | distinct values in training | offered at inference |
|---|---|---|
| `nCellsInCoarsestLevel` | 168 | 5 |
| `nPostSweeps` | 5 | 1 (frozen) |
| `nPreSweeps` | 3 | 1 (frozen) |
| `nFinestSweeps` | 3 | 1 (frozen) |
| `mergeLevels` | 2 | 1 (frozen) |
| `cacheAgglomeration` | 2 | 1 (frozen) |
| `interpolateCorrection` | 2 | 1 (frozen) |

So the menu is **more conservative than mitigation 1 requires**. Those knobs
are inside the training distribution, not far-extrapolation corners. A concrete
cost: `run_case.py` records that on pitzDaily, `nPostSweeps=0` gave +36%
iterations but only +5% wall-clock — a real effect the model has data on and
the recommender structurally cannot propose.

The menu is small because it is standing in for the **missing** mitigation 2,
not because 50 is the right number.

**Why a fixed menu stops working.** As the corpus and parameter set grow, a
hand-maintained enumeration becomes both unmaintainable and an ever-smaller
fraction of the space. It has to go.

**Why BO over the surrogate is the wrong replacement.** The instinct is to
swap the menu for Bayesian optimization against the trained model. That is a
category error. BO's machinery exists to decide *where to spend the next
expensive evaluation* — the acquisition function, the exploration/exploitation
trade-off, all of it is about sample efficiency under a costly oracle. A
forward pass through this regressor is microseconds and **batched**. There is
no sampling budget to economize. Running TPE over it pays sequential overhead
to carefully choose points that could have been evaluated 100,000 at a time,
and gets worse coverage for it.

Worse, an acquisition function rewards high predicted value *and* high
uncertainty — which is precisely the wrongly-optimistic-corner failure mode
above. Without calibrated uncertainty, BO over the surrogate is an
exploit-finder by construction.

**The actual blocker is mitigation 2, not the search method.** With a
pessimistic bound (`mean + lambda*std`) as the objective, the model's blind
spots defend themselves: sparse regions get wide error bars and the objective
pushes away from them. Then the search can be whatever is cheapest, because
the objective is no longer exploitable — e.g. draw 50k configs, one batched
forward pass, take the top 100, coordinate-descend each. Trivially parallel,
no sequential overhead, scales with dimensionality. For a mostly-categorical
space this is hard to beat.

The structure helps too: `smoother x agglomerator` is 10 combinations that can
be enumerated exhaustively, with only the numeric knobs searched inside each.

**Order of work, therefore:** uncertainty first, then widen the menu (or drop
it for sampling). Widening it now would remove the only containment currently
in place. Which uncertainty method — ensemble, MC-dropout, quantile regression
— is itself unresolved, and calibration must be *checked* rather than assumed:
an overconfident ensemble is arguably worse than the menu, because it looks
like a safety mechanism.

## Training objective: listwise ranking, with a probability output (planned)

**Status: agreed design (2026-10-04), not implemented.** `train.py` still
fits the regressor below, i.e. squared error on `log(rel_cost)`. This section
records the replacement objective and how inference uses it. Build it next
to the current regressor and compare both on the same leave-one-case-out
split before switching.

### What changes, and what does not

The **network is unchanged**: the same encoder (matrix-graph GNN + physics
scalars) and the same config input give one number per (case, config),

```
score = f(case, config)          higher = predicted faster on this case
```

Only the **training signal** changes. The regressor is told "this config
costs 0.917". The ranking version is told "within this case, this config
should score above the slower ones, by an amount set by how much slower".

### How every BO trial enters the loss

For one case with trials `x_1 … x_n` (all of its BO runs, ~90 per campaign):

1. **Model distribution.** Score every trial and take a softmax over the
   trials of that case: `q_i = exp(s_i) / Σ_j exp(s_j)`.
2. **Target distribution.** Built from the measured costs:
   `p_i ∝ exp(−log(rel_cost_i) / τ)`. Faster means more probability.
   Log-cost makes "10% faster" count the same at every cost level.
3. **Loss.** Cross-entropy `−Σ p_i log q_i`, summed over cases (ListNet).

An example with 4 of nominal's trials (micro-channel family study, τ = 0.2):

| config | measured rel. cost | target `p` |
|---|---|---|
| DIC c2, post 1 | 0.917 | 37% |
| FDIC c2, post 1 | 0.919 | 36% |
| shipped FDIC c10 | 1.000 | 24% |
| GaussSeidel c140 | 1.53 | 3% |

In a real campaign the ~90 trials share the mass, so each config's share is
far smaller, and the 3–4× disasters sit at ~0.

Every trial is a row of that target: bad configs teach "put nothing here",
good ones "put a lot here". A campaign therefore still contributes all of
its trials, which preserves the data-efficiency argument that replaced the
classifier above.

**τ (temperature)** sets how strict the target is. A small τ puts nearly
all mass on the single fastest trial, which brings back the classifier's
noisy single label. A larger τ spreads mass over everything near the best.
Set it so that configs within measurement noise (~2–5%) share mass. That
encodes the measured fact that the optimum is a **tied set** (confirmation
runs: 5–17 configs within 2 SE of the best), not one winner. Tune τ on the
leave-one-case-out split.

**Failed runs** keep their penalty cost (10× the default), so their target
mass is ~0. No special case is needed.

### Why this objective rather than squared error

- **It is the task.** The model is only ever used to *pick* a config, so
  getting the order right is the whole job and getting absolute values
  right is wasted capacity.
- **Case-level offsets cancel exactly.** A softmax is unchanged by adding a
  constant to all of a case's scores, and each case is compared only with
  itself. A shift that slows every config of a case alike (a busier
  machine, uniform concurrent load) does not change that case's targets.
  The label section below argues `rel_cost` gets most of this. The ranking
  loss makes it structural. It still does **not** cancel a *reordering*:
  the family study found that 8 concurrent runs change relative costs
  (stock GaussSeidel 1.64× shipped idle, 1.35× under load), and only
  measuring under consistent conditions fixes that.
- **Ties are represented honestly.** Two configs the measurements cannot
  separate get equal target mass, rather than one being labelled "the
  optimum" by noise.

### It does not discretise the parameter space

The softmax is over **whichever configs are in the list**: during training,
the trials of that case. It is not over a fixed menu. The config enters `f`
as the same numeric vector as now (one-hot smoother,
`log nCellsInCoarsestLevel`, sweep counts, …), so the score varies smoothly
when `nFinestSweeps` or `nCellsInCoarsestLevel` changes. Continuous knobs
(e.g. `log tolerance`, if ever searched) are just further real-valued
inputs. "No fixed menu" above still holds.

### Inference with the ranking model

1. **Choose candidates.** Any set: a fine grid, thousands of random samples
   from the continuous ranges, or (since `f` is differentiable) local
   refinement. Evaluation is microseconds and batched, as in "How the argmin
   is actually searched".
2. **Recommend the highest-scoring whole config.** Use the raw score, which
   does not depend on what else is in the list.
3. **Report probabilities** by applying the softmax over a fixed,
   meaningful candidate set. Example output:

   | candidate config | probability |
   |---|---|
   | FDIC, coarsest 44, post 0, finest 7 | 30% |
   | FDIC, coarsest 117, post 0, finest 9 | 22% |
   | DIC, coarsest 2, post 1, finest 1 | 18% |
   | … | … |

4. **Per-parameter view (optional).** Add up the probabilities of all
   candidates sharing a value, e.g. `P(smoother = FDIC)` = the sum over FDIC
   candidates, or `P(nFinestSweeps ≥ 5)`. Continuous knobs are binned into
   ranges.

Three cautions belong with any output:

- **Probabilities depend on the candidate set.** Many near-duplicate DIC
  candidates inflate DIC's summed share purely by count. Per-parameter sums
  are only meaningful over a **balanced** set, e.g. the same grid of the
  other knobs for every smoother.
- **Never assemble a config from per-parameter argmaxes.** The knobs
  interact. On case1 the best FDIC configs use 7–9 finest sweeps while the
  best DIC configs use 1–2, so "most likely smoother" plus "most likely
  sweep count" can produce a config that is good under neither. The
  recommendation is always the best *whole* config; the marginals only
  explain it.
- **Scores give relative, not absolute, cost.** The model cannot say "this
  takes 41 s". Score differences *within one case* still measure how much
  better one config is than another, so the §3.1 floor carries over
  unchanged: recommend a config only if its score beats the default's on
  the same case.

**Rejected alternative: separate softmax heads per parameter.** One head
for smoother, one for `nFinestSweeps`, and so on cannot represent the
interaction above, which case1 shows is real. Keep one probability per whole
config and derive marginals from it.

**The mitigations above still apply.** Taking the best score over a learned
model seeks wrongly-optimistic corners exactly as the argmin does, so the
candidate-set restriction and the default floor stay in force until
uncertainty exists. The ranking objective changes what is learned, not how
safely it can be searched.

## The label: what exactly is regressed

A classifier only needs the *ranking* to be right, so any monotone
distortion of the cost is harmless. A regressor fits actual values, so label
noise goes straight into the fit. `CLAUDE.md` §8 already warns that
wall-clock "risks learning cluster noise"; that warning binds harder here.

**Decision: regress relative cost**, i.e.

```
target = cost(case, config) / cost(case, default_config)
```

This normalizes out per-case scale (a 112k-cell case is slower than a 12k
one for reasons the config cannot change) *and* per-machine UNIFORM scale
(thermal throttling, competing jobs affect numerator and denominator
alike, so a slower/loaded machine moves both by roughly the same factor).
It recovers much of the robustness that made the classifier's comparative
label attractive, without giving up the data efficiency.

**What it does NOT normalize out: relative reordering across machines.**
(Flagged 2026-09-19, before any cross-machine data generation, so it isn't
discovered after the corpus is already mixed.) The claim above only holds
if a config's cost scales *uniformly* with machine speed — but different
machines can change which config is RELATIVELY faster, not just how fast
everything is in absolute terms:

- GAMG smoothers differ in memory-access pattern (e.g. `DIC`'s
  triangular-factorization sweep vs `GaussSeidel`'s), so cache size and
  memory bandwidth can shift the ranking between smoothers, not just scale
  every smoother's time by a constant.
- This gets sharper once parallelism enters (still out of scope for this
  serial-only test, per `input_map.md`'s "Constants that must be held
  fixed" — but the risk compounds there, since decomposition and
  interconnect become part of what "faster" means, and `rel_cost` as
  currently defined says nothing about that axis at all).
- `CLAUDE.md` §4.4 already puts hardware in context `c` for exactly this
  reason: *"optimal settings... are resource-dependent... or the model
  learns rules valid only on one cluster."* `rel_cost`'s normalization
  does not substitute for that — it only cancels a shared multiplicative
  factor, not a reordering.

**Practical consequence for campaign design, if machines are ever mixed
for real data generation:** switching machines *between cases* is fine —
each case's target is normalized against its own machine's own default
run, and cross-case comparison already has to tolerate absolute-scale
differences. Switching machines *between configs within the same case* is
not fine — that reintroduces exactly the noise this normalization exists
to remove, and risks silently baking one machine's ranking into what looks
like a case-level signal. If mixing ever happens, log which machine each
row ran on (not currently a `RunResult` field — would need adding to
`run_case.py`) so this can be audited rather than assumed away.

Still open: whether the underlying `cost` is **iteration count**
(reproducible, hardware-independent) or `log(wall-clock)`. Both are already
being logged per the plan's "log both, decide later" decision, so this is
decidable from data rather than now. Note iteration count sidesteps the
memory/cache reordering risk above but not the parallel/interconnect one.

## Regressor → classifier: three routes, and why order matters

The regressor can become a classifier at any time:

**1. Wrap it in an argmin (free, no retraining).**

```
classify(case) = argmin over menu configs of regressor(case, config)
```

This means the regressor **strictly dominates** the classifier in
capability: anything the classifier could output, the regressor can produce,
plus it can score off-menu configurations. It also recovers the mechanism
test's headline metric (vs. the majority-config baseline) for free.

Note this is the *safest* inference configuration too: restricted to the
menu, every candidate has real measurements behind it, which largely
contains the exploit problem above.

**2. Distil it.** Sweep the regressor over the menu for each case to
generate labels, then train a classifier on `(case → label)`. The labels can
cover cases that were **never solved** — build hundreds of distorted meshes,
dump their matrices (~0.5s each), let the regressor label them all. Far more
classifier training data than the solve budget would ever allow, at the cost
of trusting the regressor.

**3. Shared encoder, two heads.**

```
                        ┌─> cost head    -> predicted cost (all BO rows)
graph + physics --GNN───┤
                        └─> config head  -> softmax over menu (winners only)
```

Multi-task: the cost head sees every trial and so teaches the shared encoder
well, effectively regularizing the representation the classifier head uses.
Cheap to add later without discarding anything.

(Largely superseded by the planned listwise-ranking objective, "Training
objective" above. It produces the classifier's probability output from a
single head, and it trains that output on *every* trial rather than on
winners only.)

**The asymmetry that decides the build order:**

- regressor → classifier: easy (three routes above, one of them free)
- classifier → regressor: **impossible** without re-running the campaign,
  because classifier training keeps only the argmax and discards the costs

So **collect `(case, config, cost)` triples** regardless of which model is
trained first. That format always collapses to classifier labels; labels
never expand back into costs.

## Consequences for campaign design

- **BO trials are no longer wasted on non-winners** — every trial is a
  training row. This was the main argument for an exhaustive dense
  (case × config) table, so **the dense table becomes optional** rather than
  mandatory.
- **BO is still reconnaissance, not just data generation.** The
  highest-value early question is unchanged and is a `CLAUDE.md` §9.2
  "fail fast" check: *do different cases actually have different optima?*
  If one configuration wins everywhere, no model — regressor or classifier —
  can beat "always recommend that configuration", and the project premise
  fails. Answer this on ~4 diverse cases before scaling anything.
- **Spend compute across cases, not deep on one.** 200 trials on one case
  and 40 trials on each of 5 cases cost the same; the latter also answers
  the question above. For a regressor, case diversity is what buys
  generalization.
- **Exploration weight should be high** (per the user's suggestion), since
  the goal is landscape coverage for a regressor, not just locating one
  optimum. Caveat: this space is largely **categorical** (`smoother`,
  `agglomerator`, `cacheAgglomeration`), and GP-based BO's advantage over
  Latin-hypercube/random sampling is much weaker on categorical spaces than
  on continuous ones. Worth checking that the BO machinery earns its
  complexity here rather than assuming it does.

## Blocking unknown

**How long is one converged `simpleFoam` solve?** Still unmeasured —
everything run so far has been matrix dumps (first pEqn assembly, then exit,
~0.5s). A label-generating run is a completely different cost, and every
campaign-sizing question bottoms out here. Distorted meshes converge *worse*
(that is the point of them), and bad GAMG configs are slow *by definition*,
so the average will exceed the default-config baseline.

Rough sensitivity, for 4 cases × 40 trials + 20 cases × 15 configs ≈ 460
solves:

| per-solve time | total |
|---|---|
| 10 s | ~1.3 h |
| 60 s | ~7.7 h |
| 120 s | ~15 h |

One timed default-settings solve on pitzDaily resolves which regime applies.

## Open questions

- **Uncertainty from day one, or mean-prediction first?** ~~Leaning day one~~
  — **settled by events: mean-prediction shipped first**, with the fixed
  candidate menu as containment. That was the right call for getting an
  end-to-end path working, but it is now the binding constraint: the menu
  cannot grow until a pessimistic bound exists (see "How the argmin is
  actually searched"), and §3.1 abstention is currently the crude
  "predicted no better than default" rule rather than a calibrated signal.
  **This is the highest-value remaining modelling work.** Open sub-question:
  which method (ensemble / MC-dropout / quantile regression), and how
  calibration gets *verified* rather than assumed — an overconfident
  ensemble is worse than the menu, because it looks like a safety mechanism.
- **Iterations or `log(wall-clock)`** as the underlying cost (see "The
  label" above).
- **Ranking objective vs squared error** (see "Training objective"). Does the
  listwise loss pick better configs on held-out cases than the current
  regressor? Compare both on the same leave-one-case-out split, using the
  share of the confirmed optimum's speedup captured and whether the pick
  falls in the confirmed tied set. Sub-question: the value of τ.
- **Keep a classifier baseline?** Route 1 gives it for free, so there is no
  strong reason not to report it alongside.
- **Does BO beat random/LHS sampling** on this mostly-categorical space
  enough to justify the extra machinery? (This is a question about
  *label generation*, where evaluations are real solves. It does **not**
  apply to inference-time search over the surrogate, where evaluation is
  free and batched — see "How the argmin is actually searched".)

## Provenance: what the model does NOT know, and why that needs handling

**The observation.** Across the pitzDaily refinement ladder, nothing in the
model's input says *"this is the same case, just refined"*:

| input | 3k mesh | 110k mesh | model sees a difference? |
|---|---|---|---|
| `nCells` scalar | 3,093 | 110,025 | yes — the only clean size signal |
| matrix graph | 3,093 nodes | 110,025 nodes | yes, structurally |
| `alpha` per node | ~1.0 | ~1.0 | no (BC-adjacency only, per `step0_report.md`) |
| `log(Re)`, `log(nu)` | identical | identical | **no** |
| BC node features | same types | same types | **no** |

So the five ladder entries look like five unrelated cases that happen to
share a Reynolds number.

**This is arguably correct for the model.** At deployment a user hands over
one case; there is no "which family is this" label to look up. `CLAUDE.md`'s
context `c` is *computed* from the case, never retrieved. A model that relied
on family identity would be unusable.

**But it is not acceptable for evaluation.** If a coarse pitzDaily lands in
train and a fine pitzDaily in test, the model has effectively seen the test
geometry: test scores inflate and we would wrongly conclude it generalizes
across geometries when it is really recognizing pitzDaily. With the
distortion axes multiplying each base case into dozens of variants, variants
outnumber base cases heavily, so this is the single easiest way to produce a
fake result.

**Fix implemented:** `case_provenance.py` writes an
`accelfoam_provenance.json` into every generated variant recording
`base_case`, `axis`, `param` and `parent`. `refine_mesh.py`,
`grade_mesh.py` and `jitter_mesh.py` all write it automatically, and
`run_case.py` copies `base_case` / `variant_axis` / `variant_param` onto
every result row. Chained distortions inherit the original `base_case`, so
refine-then-jitter still reports `pitzDaily`.

Two deliberate design points:

- **Provenance is dataset metadata, never a model feature.** It exists only
  to group cases when splitting. Feeding it to the model would be the
  leakage it is meant to prevent.
- **A missing provenance file is reported loudly** (`group_key` returns
  `UNKNOWN_PROVENANCE:<dir>`) rather than defaulting to "this is its own
  base case", which would silently defeat the split.

**A diagnostic this enables later.** Once an encoder exists: embed every
variant and check that variants of one base case cluster together and
separate from other base cases. If refinements of the same geometry do *not*
land near each other, the encoder is keying on resolution artifacts rather
than geometry — which would directly undermine cheap→expensive transfer,
since that is precisely the ask of recognising a coarse and a fine case as
the same kind of problem. This is a sharper test of the encoder than
cost-prediction accuracy alone.
