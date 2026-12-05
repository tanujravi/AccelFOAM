# AccelFOAM

An agent that reduces the computation time of OpenFOAM simulations.

## Idea

OpenFOAM runtimes depend heavily on choices that are usually made by hand: linear
solver and preconditioner settings, GAMG parameters, discretization schemes, domain
decomposition. Tuning these per case is tedious, needs expertise, and is expensive
because every trial is a solve.

Bayesian optimization can tune these settings for one case, and people have done
that. The problem is that the knowledge dies with the case. A new geometry starts
from zero.

AccelFOAM is an attempt to make that knowledge carry over. The bet is that a case
can be described by a compact descriptor computed from the mesh alone, without
solving it, and that an optimizer conditioned on this descriptor can reuse what it
learned on earlier cases. Cheap cases are affordable to run hundreds of times, so
they can form the training corpus. The expensive case then only needs a handful of
evaluations, or none.

## Objectives

- Reduce wall-clock time of OpenFOAM runs without changing the physics or the
  accuracy of the result.
- Learn across cases rather than per case. Every run should make the next one
  cheaper.
- Train on cheap, small cases and deploy on large, expensive ones.
- Pull more than one lever. Solver settings first, then decomposition, schemes,
  warm starts, and whatever else turns out to matter.
- Keep the whole thing usable on a normal case directory, without the user
  rewriting their setup.

## Design sketch

A mesh encoder produces an embedding of the case. The embedding describes the
case, it does not pick the settings. A surrogate model is fit over the joint space
of settings and embeddings, so a new case only needs its embedding computed before
the surrogate can make a prediction. An orchestration layer decides how much
optimization to spend on a given case, which levers to pull, and what to do when a
configuration diverges. Every run is persisted so the system compounds.

## Repository layout

```
src/
  accelfoam_tools/   the domain: what the system can do to a case.
                     Imports no agent code, so it is equally usable from a
                     script, a notebook or an MCP server.
  harness/           a natural-language front-end over those tools.
                     See src/harness/README.md.

research/
  mesh_using_GNN/
    gamg_surrogate_test/   the mechanism test that produced the current
                           cost regressor: BO campaigns, the dataset, the
                           trained checkpoint, and the reports.
  llm/ideas.md             why the LLM is a dispatcher and not an optimizer.

CLAUDE.md            the project charter. The deployment contract in Sec 3
                     is the binding constraint on everything above.
```

## What runs today

A first end-to-end path exists for one lever (GAMG settings on the pressure
equation):

```
case directory
  -> simpleFoamDump dumps the pressure matrix at the initial field (~0.5s)
  -> graph + physics scalars + candidate config
  -> frozen cost regressor predicts relative cost
  -> argmin over a candidate menu, floored at the OpenFOAM default
  -> recommendation, or an abstention
```

Driven either directly (`from accelfoam_tools.gamg import recommend_gamg`) or
through the chat front-end (`accelfoam --case <dir>`).

It is a **mechanism test, not production**: the checkpoint is trained on three
base cases with none held out, the candidate menu covers 50 of ~18,000 discrete
configurations, and uncertainty estimation is not implemented. See
`research/mesh_using_GNN/gamg_surrogate_test/model_report.md` for what has and
has not been shown.

## Open risks

These are assumptions the project rests on, none of them established yet.

- The cost ranking of solver settings may not survive the jump in scale. What is
  fastest at ten thousand cells may not be fastest at fifty million, because
  communication overhead dominates differently. If the ranking does not hold,
  transfer fails no matter how good the descriptor is.
- Meta-learning interpolates, it does not extrapolate. The cheap corpus has to
  bracket the expensive target in whatever space actually governs solver cost.
- Wall-clock time is hardware and decomposition dependent, so training on it risks
  learning the cluster rather than the problem.
- Labels are not free. Each case needs many solves to characterize, and distorted
  meshes will sometimes diverge and produce no label at all.

## To do

The order matters. The GNN comes first, because the BO transfer check needs a
context vector to condition on, and that context is what the GNN produces.

**GNN** — first pass done, on the matrix graph rather than the mesh graph

- [x] Settle the graph representation. The dumped pressure `lduMatrix` is used
      directly (cells as nodes, internal faces as edges), not the raw polyMesh —
      the matrix carries the physics, not just the geometry.
- [x] Pick node and edge features. See `input_map.md` for the current 7 node /
      1 edge / 4 scalar contract.
- [x] Write the converter and confirm it round-trips. `parse_pmatrix.py` plus
      `build_dataset.py::build_case_graph`.
- [x] Confirm the encoder beats naive baselines. It does, on the case where the
      fixed-config baseline fails worst (8% -> 96% captured speedup) — but on
      n=3 base cases, which is why this stays provisional (`model_report.md`).
- [ ] Check whether the embedding transfers across the cheap -> expensive gap.
      Partially probed by the refinement ladder (`scale_invariance_report.md`);
      not settled.
- [ ] Measure embedding time on a genuinely large mesh and confirm it is far
      below one solve.

**BO transfer check** — the machinery exists; the transfer question does not

- [x] Build a single-case BO loop over GAMG settings against a real case.
      `bo_campaign.py`, Optuna TPE (chosen over a GP because the space is
      heavily categorical).
- [x] Define the objective portably. `rel_cost = cost / cost(default)`, which
      normalizes out per-case scale and uniform per-machine speed. Both
      iteration counts and timings are recorded because they disagree, and the
      disagreement is itself signal.
- [x] Run campaigns and keep every evaluation. 618 rows across 3 base cases.
- [x] Fit a surrogate over the joint (case, config) space. A cost **regressor**,
      not a classifier — a classifier collapses a whole campaign into one label.
      See `cost_regressor_design.md`.
- [ ] Test cheap -> expensive transfer on a held-out medium case. **This is the
      core assumption and it is still untested.**

**Data generation**

- [ ] Design a data generation pipeline once the two checks above have reported.
      Their results say what has to be recorded per case, so designing it earlier
      means designing it twice.
- [ ] Work out what each per-case BO run has to emit to train the contextual
      surrogate across cases. Every evaluation and its cost, not just the optimum.
- [ ] Aim for automation. A case in, a set of evaluations out, no manual steps
      between.
- [ ] For the first attempt use the OpenFOAM tutorials as the corpus. They are
      already varied, already validated, and already there.

**Recommendation quality**

- [ ] Uncertainty estimation. Currently the argmin minimizes the predicted mean,
      which actively seeks the model's wrongly-optimistic corners. The fix is to
      minimize a pessimistic bound (`mean + lambda*std`), which does double duty
      as Sec 3.1's abstention signal. The fixed candidate menu is a stand-in for
      this and is the reason it stays small.
- [ ] Widen the candidate menu once uncertainty exists. It currently covers 50 of
      ~18,000 discrete configs, freezing six knobs that BO did explore.
- [ ] Listwise ranking objective (agreed design, not built). The same network
      is trained to rank each case's BO trials, with a softmax matched to a
      cost-derived target, instead of regressing each trial's cost. Inference
      recommends the top-scoring config and reports probabilities per
      candidate, and summed per parameter. Compare against the current
      regressor on the leave-one-case-out split. See
      `research/mesh_using_GNN/gamg_surrogate_test/cost_regressor_design.md`,
      "Training objective".

**Harness LLM ops** — the gates exist; the evidence that they hold does not

- [ ] Make the live-model check in `src/harness/README.md` a runnable suite
      rather than a table of one afternoon's results. Each row is already a
      boolean — "optimize my GAMG settings" must reach `recommend_gamg` with no
      EXPENSIVE call — so routing accuracy and gate-escape rate are measurable,
      not a judgement call. `tests/test_harness.py` covers the dispatcher with
      no model in the loop; this covers the model's choices, which is where
      prompt and schema changes actually land.
- [ ] Pin the model, and record which one served every eval run. Free
      OpenRouter routes disappear without notice (`deepseek-v4-flash-0731:free`
      did, mid-session), and a model that changes underneath the suite measures
      the model rather than the change being tested.
- [ ] Persist per-turn traces — prompt, tool calls, refusals, tokens, latency —
      so a bad route can be read back instead of reproduced. The ledger records
      recommendations, not the conversation that led to them; these are
      different artifacts and only one of them exists.
- [ ] Adversarial routing cases, aimed at the known soft spots: the `bash`
      backdoor past the regex enumeration (`./run.sh` lands on `ask`, not
      `deny`), rephrasings that should still reach the optimizer, and requests
      that should route nowhere. Count prevented solves as the headline number —
      the cost of a miss here is CPU-hours, not a wasted turn.
- [ ] Version the system prompt and tool descriptions alongside their scores, so
      conditional-schema and wording changes can be attributed. With tools per
      lever this becomes the main accuracy lever, and §6 adds decomposition
      tools to disambiguate against.

**Later**

- [ ] Domain decomposition. Extend the search space beyond the linear solver to the
      decomposition method and the core count. Nothing built yet.

## Status

Early and exploratory. One lever (GAMG) works end to end on a frozen checkpoint,
with a chat front-end over it. The core transfer assumption — that cost rankings
learned on cheap cases survive the jump in scale — **has not been tested**. That
is still the next thing.
