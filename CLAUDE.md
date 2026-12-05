# AccelFOAM

**An agent that reduces the computation time of OpenFOAM simulations.**

AccelFOAM looks at an OpenFOAM case folder and automatically recommends settings that make it run faster — solver settings, domain decomposition, and other cost drivers. The recommendation model is **pre-trained and frozen**: it does not run an optimization campaign on your case.

This document is a working overview — what the project is, the ideas gathered so far, and the open questions. It is meant to bring a new reader (human or AI assistant) up to speed. It is intentionally honest about what is established versus hypothetical, and about what is borrowed versus novel. Nothing here is a finished result; this is a design in progress.

---

## 1. Problem

OpenFOAM simulations are computationally expensive, and their cost depends heavily on choices usually made by hand: linear-solver and preconditioner settings (GAMG smoother, sweep counts, coarsening ratio, `nCellsInCoarsestLevel`, tolerances), domain decomposition, discretization schemes, corrector counts, and more. Tuning these per case is tedious, requires real expertise, and is itself expensive because every trial is a solve.

Bayesian optimization (BO) can tune these for a *single* case, and prior work has done exactly that. But that knowledge is thrown away: the next case starts from scratch. Worse, running a BO campaign on an expensive case defeats the purpose — nobody with a 50M-cell external-aero case wants to spend dozens of solves discovering settings.

## 2. Objective

Build a system that **recommends good settings for an unseen case in one shot**, with no search on the user's case, by learning from optimization campaigns run offline on cheap cases.

The distinctive research bet:

> **Learn transferable structure on cheap (low-compute) cases and carry it over to expensive (high-compute) cases** — train on tutorial-scale and purposely distorted meshes, deploy on something like external flow over an automobile.

The goal covers **every available lever**, not solver settings alone: decomposition, correctors, tolerances, schemes, warm-starts, I/O.

The literature name for the deployment pattern is **per-instance algorithm configuration** (instance-specific algorithm configuration) — features in, configuration out, no search at solve time. The canonical precedent is SATzilla. The training-time machinery is meta-learning / transfer BO.

## 3. Deployment contract (what the system does and does not do)

This is the defining design decision of the project and should not be quietly relaxed.

**At deployment the model is frozen.** No BO, no surrogate updating, no acquisition function, no trial-and-error on the user's case. Point it at a case folder; it computes the case context, queries the pre-trained model, and emits a recommendation.

**BO is a training-time mechanism only.** Its job is to generate labels offline: many BO campaigns across many cheap cases, producing the `(configuration → cost)` data the recommendation model is fitted on.

**Permitted at deployment — measurement, not search.** Bounded, known cost; no solver optimization loop:

- parsing `system/`, `constant/`, `0/` dictionaries
- `checkMesh` and mesh-quality metrics
- computing the GNN embedding / case context
- running `decomposePar` and scoring partition quality (cheap, no solve)
- *(optional, under discussion)* a short probe run of a few iterations — see §4.5. Not BO, costs seconds, but it is the one thing that reveals runtime behaviour. If probes are excluded, mark them training-only and accept that the model is blind to actual residual/imbalance behaviour.

**Not permitted at deployment:** full or partial BO campaigns, iterative trial-and-error over configurations, anything whose cost scales with a search budget.

**Permitted, and worth stating because it looks like search:** if the model is a **cost regressor** over the joint `(c, x)` space (as the first implementation is — see §7 and `research/mesh_using_GNN/gamg_surrogate_test/cost_regressor_design.md`), recommending a configuration means evaluating the network over many candidate `x` and taking the best one: the `argmin` of predicted cost today, or the highest score under the planned ranking objective, which also reports a probability per candidate (§12). This is **inside** the contract: it runs no solver, touches no CFD, and costs milliseconds for a fixed candidate set — the same category as computing the GNN embedding. What §3 forbids is trial-and-error where each trial *is a solve*. The distinction is the cost of a trial, not the existence of an optimization loop. One real caveat: `argmin` over a learned surrogate actively seeks the configuration where the model is most wrongly optimistic, so the candidate set must be restricted to configurations near training data, and §3.1's "never worse than default" floor becomes load-bearing rather than decorative.

**The LLM's role is front-end, not optimizer.** It parses the case, invokes the encoder, queries the frozen model, sanity-checks the output, explains the reasoning, and writes the dictionaries. This is genuinely useful — but "agent" here means an expert system with good I/O, not an autonomous searcher. Stating this plainly avoids misleading a reader.

Concretely, the pattern is **natural-language dispatch**: the user describes what they want ("optimize my GAMG solver settings"), and the LLM routes that request to the appropriate optimizer, gathers its inputs, invokes it, and explains the result. Dispatch is not search — each invocation has bounded, known cost — so this sits inside the contract as written.

**This is now implemented** in `src/harness/` (the agent shell) over `src/accelfoam_tools/` (the domain). The part worth naming here is that §3 is enforced **structurally, not by prompt**: every tool declares a cost tier, and tools whose cost scales with a search budget (`bo_campaign`, `run_case`) are *denied* — not merely gated behind an approval prompt — until the user unlocks them in their own turn. The model cannot unlock them and is told so. A rule stated only in a system prompt is one a model can reason its way around; a rule in the dispatcher is not. See `src/harness/README.md`. One consequence worth naming: the user may **scope** which levers are in play, and a scoped request is a genuinely different query to the frozen model than an unconstrained one, since it asks for a recommendation over a subset of `x` with the rest held fixed. Scoping interacts with §6's finding that decomposition and solver settings are not independent, so a scoped answer can be worse than the joint one; the front-end should say so rather than silently honouring the constraint. See `research/llm/ideas.md`.

An iterative inspect → modify → simulate → evaluate → refine agent that optimizes on the user's own case is explicitly **out of contract** — it is exactly the "iterative trial-and-error over configurations" ruled out above. `research/llm/ideas.md` records it as a rejected alternative, revisitable only via an argued change to this section. On build-vs-buy for the LLM itself: use an existing frontier model rather than training a bespoke OpenFOAM LLM. Fine-tuning would need a corpus of OpenFOAM reasoning traces that does not exist and would be costly to build, while the front-end role above — parsing dictionaries, calling the encoder, writing files — is already within a frontier model's capability. The research value in this project is the GNN and the cost model; a bespoke LLM would be a large distraction from both.

### 3.1 Abstention is mandatory

With inference-time BO, a bad recommendation is corrected by measurement within a few trials. Zero-shot, a bad recommendation simply runs — possibly slower than the default, possibly diverging. The safety net is gone, so:

- The model **must** be able to say *"this case is unlike anything I trained on — use the conservative default."*
- This argues for keeping a **GP-style surrogate offline** rather than a plain regression network: calibrated posterior variance comes for free, and high variance is the abstention signal.
- **Never recommend something worse than the OpenFOAM default.** Falling back is a success, not a failure.

### 3.2 Coverage becomes everything

Without adaptation, accuracy depends entirely on the training distribution bracketing the target case. The cheap→expensive bet is *more* load-bearing under this design, not less. This raises the stakes on corpus design (§9) and on the coverage risk in §8.

## 4. Representing an OpenFOAM case

The system is handed a case directory and knows nothing about the simulation. Everything depends on turning that directory into a representation. One distinction organizes all of it:

- **Context `c`** — what the case *is*. Fixed, given. Mesh, boundary conditions, physics, application, hardware. This is what must transfer across cases.
- **Decision variables `x`** — what the system is allowed to *change*. Solver settings, decomposition, schemes, correctors, tolerances.

These are easy to conflate. `fvSolution` entries are **not** context — they are exactly what is being recommended. Treating them as context would be circular (the model would learn "cases with good settings are fast"). Their *current* values are still useful as a human-chosen prior and as a fallback, but they sit on the `x` side.

### 4.1 Mesh → graph (GNN) + scale-invariant statistics

The mesh is the natural graph: cells are nodes, internal faces are edges, and the discretization matrix's sparsity pattern is the adjacency.

- **Node/cell features:** volume, aspect ratio, non-orthogonality, skewness, expansion ratio to neighbours, wall distance, diagonal dominance and diagonal decay of the matrix row.
- **Edge/face features:** face area, non-orthogonality angle, off-diagonal coefficient magnitude.
- **Graph-level features:** cell count, cell-type mix (hex/tet/poly), bounding-box aspect ratio, estimated condition number, min/max cell volume ratio, refinement-level distribution.

Two hard constraints:

- **Scale.** A 50M-cell mesh cannot be message-passed directly. Use hierarchical coarsening (AMG-style agglomeration — conveniently mirroring what GAMG itself does) or subgraph sampling, pooled to a fixed-size embedding.
- **Scale-invariance.** For cheap→expensive transfer most features must be *distributional* (histograms/quantiles), not absolute. Absolute size does matter for cost, so pass cell count and core count as **explicit separate scale variables** — the model should *learn* scale dependence, not be confused by it.

**Cheap baseline to beat:** mesh-quality histograms plus a handful of scalars, no GNN. Surprisingly strong; it must be the control.

**Measured (2026-10-03, `research/mesh_using_GNN/refinement_study/`): mesh *type* is the strongest signal found so far, so the encoder must see it.** On the same pitzDaily geometry and resolution, the optimal GAMG smoother family flips from DIC on the structured hex mesh to GaussSeidel on the unstructured (prism + prism-layer) mesh. Each mesh's optimum loses 0.25–0.36 of default pressure-solve time on the other. Refinement, jitter, Re, grading and initial field did not move the optimum. So descriptors of mesh topology (degree distribution, cell-type mix, face-area weights) matter more than resolution invariance, and cell count belongs in the model as the explicit scalar this section already calls for: it moves *how much* is gained, not *which* config wins.

### 4.2 Boundary conditions → typed graph features, not free text

BCs live *on the mesh boundary*, so the clean representation is not a separate encoder but **boundary faces as typed nodes in the same graph**. Each patch contributes: patch type (wall / inlet / outlet / symmetry / cyclic / AMI / empty / wedge), BC type per field (`fixedValue`, `zeroGradient`, `inletOutlet`, `noSlip`, wall functions, `codedFixedValue`, …), numeric values, patch area, face count.

This unifies mesh and BCs into one object, which is the right structure — geometry and BCs jointly determine the matrix, and stiff or badly-posed BCs are a genuine cost driver.

**Parse first, LLM second.** OpenFOAM dictionaries are structured and should be parsed deterministically into a typed schema: fast, reliable, no hallucination. The LLM handles only what a parser cannot — user-coded entries (`codedFixedValue`, custom BCs), inconsistent or hand-edited dictionaries, free-form comments carrying intent. Using an LLM as the *primary* BC reader would be slower and less reliable for no gain.

### 4.3 Application and physics → categorical embedding + dimensionless numbers

The solver application (`simpleFoam`, `interFoam`, `rhoCentralFoam`, `chtMultiRegionFoam`, `reactingParcelFoam`, …) is a small closed vocabulary — a **learned embedding table** beats one-hot, since related solvers can sit near each other.

Alongside the label, derive the **physics regime** from BCs plus `constant/` properties, because that is what actually governs cost and it transfers across geometries: Reynolds number, Mach number, Prandtl/Rayleigh, Courant number and time-step policy, Stokes number (Lagrangian), estimated y⁺, steady vs transient, turbulence model and wall treatment (RANS/LES/DNS — very different cost profiles), number of transported fields/species/phases, and active extra physics (radiation, chemistry, AMR, MRF, dynamic mesh).

Cheap to compute and far more transferable than the solver name alone.

### 4.4 Hardware and resources → part of the context, not an afterthought

Optimal settings — decomposition above all — are resource-dependent. Core count, node count, cores per node, interconnect, and memory bandwidth must be in `c`, or the model learns rules valid only on one cluster. This is also why wall-clock alone is a poor training objective (§8).

### 4.5 Cheap dynamic probe (optional at deployment, valuable at training)

A static case folder describes the setup but says nothing about *runtime behaviour*. A short probe — a few iterations or time steps — costs seconds to minutes and yields: initial residual trajectory, iterations-to-converge, time per step, actual rank imbalance, and whether it diverges at all.

At **training time** this is unambiguously worth computing. At **deployment** it is the one borderline case under §3: it is not BO and its cost is bounded, but it does touch the solver. Recommended: allow it as an opt-in flag, defaulting on for large cases where seconds of probe protect hours of run. If excluded, the model must work from static features alone — a real accuracy cost that should be measured, not assumed away.

### 4.6 Initial field → context, and possibly a decision

**Status: idea only. The structure is unresolved and is a research question, not a design decision taken here.**

**The observation.** The discretized pressure matrix depends on the mesh *and* on the field. Same mesh, different initial state → different coefficients → different condition number → different iteration count to solve. This was first noted in `research/mesh_using_GNN/ideas.md`: *"this matrix changes even though mesh remains constant and is obviously influenced by the physics of the problem"*, alongside the question *"can we incorporate field data into the GNN, i mean not the time varying but the initial field."*

**Why this matters for §4 as currently written.** Context `c` is presently mesh + BCs + physics scalars + hardware. If the field materially moves solve cost, then mesh-only characterization is predicting a matrix property from part of its inputs, and there is an accuracy ceiling that will be hard to diagnose — it will present as *"the encoder isn't good enough"* when the real cause is a missing input. This holds whether or not a recommender is ever built.

**Two readings of the idea.** They are different projects and should not be conflated:

- **Field as input.** Per-cell field values become extra node features on the existing graph. Purely additive to §4.1; sharpens the cost prediction the project already wants.
- **Field as output.** The model proposes an initial state. This spans a wide range — from *selecting* among cheaply generated candidates (`potentialFoam`, uniform variants at different levels, `mapFields` from a coarse pre-run, region-wise presets) up to *emitting* a coarse field directly.

**Why this could be more than "everybody does `potentialFoam`."** The novelty is not initializing — that is table stakes. It is choosing the initial state by **predicted numerical difficulty** rather than by physical plausibility. Standard practice reaches for `potentialFoam` because it is physically sensible, not because anyone has asked whether it minimizes iteration count for this particular mesh and solver configuration. Selecting an initial state to minimize predicted solve cost is, as far as we know, not done.

**Hard constraint: steady-state only.** For a steady-state run the initial field is pure numerics — it changes the path to convergence, not the converged answer. For a **transient** case the initial condition *is* physics and must never be touched. Any implementation must detect the regime and refuse to act on transient cases.

**Safety.** A physically inconsistent guess (mass-imbalanced `U`, negative `k`, a `p` field inconsistent with `U`) can diverge within the first few iterations — strictly worse than a uniform start. Whatever form this takes needs a projection or validity step to preserve the §3.1 guarantee of never being worse than the default.

**Open questions — all unresolved, to be settled by research:**

- **Does the initial field measurably change iteration count on a fixed mesh, and by how much?** This gates everything else. If the spread across reasonable initializations is small, the whole branch collapses.
- **Graph-level or node-level output?** Characterizing a mesh to pick a solver needs a pooled, graph-level embedding. Recommending a field needs a per-cell, node-level output. Same graph and features, different output rank — one encoder with two heads, or two separate models?
- **Does §7's "pretrain, freeze, extend" survive?** An encoder trained to pool has been trained to discard per-cell spatial detail, which is exactly what a node-level head needs. The frozen-embedding strategy may not carry over.
- **What happens to the `c` / `x` split?** If the field is both context and something the system chooses, it is on both sides of the §4 distinction. A two-stage structure (choose the init, then condition the config recommendation on the resulting field) is one possible resolution — not a settled one.
- **What is the label?** Cost, or field values? These imply different data pipelines: log-scraped scalars versus stored converged fields.
- **Is plain GCN adequate?** Edge features (face area, non-orthogonality angle, off-diagonal coefficient magnitude) are where the matrix structure lives, and plain GCN ignores them. An edge-conditioned convolution may be required — a choice shared with §4.1 either way.
- **Does this stay inside §3?** A coarse pre-run used to build a candidate is bounded-cost preprocessing rather than search, which appears to be permitted — but this should be argued explicitly, not assumed.

**Extension:** §4.7 proposes that the system *predict* this field rather than requiring it as an input. That is the natural continuation of this section — but it is gated on the first open question above. If the initial field does not move solve cost, predicting it is pointless.

### 4.7 Low-order flow prediction as a cost feature

**Status: idea only, and the most speculative thing in this document. Recorded because it is the strongest framing found so far, not because it is settled.**

**The bottleneck being addressed.** Solve cost depends on flow structure — how complicated the wake is, where separation happens, how steep the gradients are — and that structure is not known before the solve. It is also why different timesteps of the *same* case take different numbers of pressure iterations: the flow develops, so the conditioning changes. Static mesh features cannot see any of this. §4.1–§4.4 describe a case that has not run yet; the thing that actually drives cost only exists once it has.

**The proposal.** A GNN produces a deliberately coarse, explicitly **not accurate** estimate of the flow. Matrix and conditioning properties are derived from that estimate. Those properties feed the cost model that ranks configurations. The chain is:

> coarse flow estimate → matrix / conditioning properties → predicted cost per configuration → recommended configuration

**Why the low accuracy bar is the whole point.** The estimate is an *internal feature*, never shown to the user and never presented as a result. It therefore has to be good enough to **rank configurations correctly**, and no better. It is evaluated on ranking quality, never on field error. This is the distinction that separates §4.7 from surrogate CFD: the output of the system is still a configuration, and the solver still computes the answer. Stating the evaluation metric this way is what makes the claim defensible — see §10.

**Relationship to §4.6.** §4.6 asks whether the field is a useful *input* to the cost model. §4.7 says the system can *predict* that input instead of being handed it. §4.7 therefore subsumes §4.6's motivation, but depends on §4.6's gating question being answered affirmatively first.

**Two modes — both open, neither chosen:**

- **One-shot coarse estimate.** A single forward pass giving a rough picture of the developed flow: wake location, recirculation zones, stagnation, approximate gradients. No rollout, no error accumulation. Cheap enough to plausibly sit inside §3's bounded-cost rule. This matches the original phrasing of the idea — *"a fair idea of how the simulation would look."*
- **Time-stepped rollout.** Predicts the trajectory rather than a single state, addressing per-timestep conditioning variance directly and in principle enabling per-timestep configuration choices. Autoregressive, so error accumulates; competes directly with MeshGraphNet-style work; and its cost may not fit inside §3 at all.

The one-shot mode is the cheaper hypothesis and the one that fits the existing contract. The rollout mode is what a per-timestep story would require. Which one the cost model actually *needs* is unknown.

**Open questions — all unresolved:**

- **Which mode does the cost model need?** If configuration ranking is stable over the run, one-shot suffices and rollout is wasted effort. If the best configuration genuinely changes as the flow develops, one-shot cannot express that.
- **How coarse is coarse enough?** There must be a resolution below which the derived matrix properties stop carrying ranking signal. Where it sits is unknown, and it may be uncomfortably close to full accuracy — see the risk in §8.
- **What is the training label?** Coarse flow prediction needs field data (stored solutions), which is a different and heavier data pipeline than log-scraped iteration counts.
- **Derived properties, or the field itself?** Whether to compute matrix/conditioning features from the predicted flow and feed those, or feed the predicted field straight into the cost model and let it learn the mapping.
- **Does either mode stay inside §3?** One-shot is bounded-cost and probably permitted. Rollout may not be. Argue this explicitly rather than assuming it.

### 4.8 The splitting factor `r` as a derived context feature

**Status: idea only, but unusually cheap to test and with a clear first experiment.**

**The observation.** Pressure–velocity coupling (SIMPLE/PISO/PIMPLE) works by neglecting one term: the correction in a cell caused by corrections in its neighbours. The size of what is dropped is governed by the ratio of neighbour coefficients to the diagonal,

```
r = Σ a_N / a_P = (Co + 2d) / (1 + Co + 2d)
```

where `Co` is the Courant number and `d` the diffusion number. The derivation and its consequences are written up in `research/solver_background/pressure_velocity_coupling.md`. What matters here is that `r` predicts, on a model problem, both how many inner correctors are needed (the splitting error decays roughly as `r^k`) and whether outer correctors are needed at all.

**Why this is interesting for this project.** §4.1–§4.4 build a case context from mesh statistics, BCs, physics scalars and hardware. `r` is a candidate context feature of a different kind: it is not a descriptive statistic but a **quantity with a derivation behind it that already claims to predict a configuration choice**. If it holds up, it directly targets two levers (`nCorrectors`, `nOuterCorrectors`, and through `maxCo` the time-step policy) that CLAUDE.md §5 ranks above the GAMG settings the current regressor tunes, and that are presently untouched.

It is also cheap in exactly the way §3 requires. Both `Co` and `d` per cell need only the mesh (cell volumes, face areas), the boundary conditions (a velocity scale), `nu` from `constant/`, and a candidate `deltaT`. No solve. A per-cell `r` field can be reduced to the distributional features §4.1 already calls for — max, high quantiles, the fraction of cells above a threshold — and the near-wall behaviour of §9 in that document suggests the tail matters more than the mean.

**The specific question to answer.** Does a statically computed `r` distribution predict the measured optimum `(maxCo, nCorrectors, nOuterCorrectors)`? Concretely: sweep those three on a handful of cases, record time-to-converge, and check whether the argmin correlates with the predicted `r` — better than cell count or mean non-orthogonality do.

**Why it is worth doing early.** It is a **falsifiable, non-ML experiment** that needs no GNN, no BO campaign and no trained model — a sweep plus a mesh calculation. If `r` predicts well, it is a strong hand-crafted feature and a strong baseline for the §7 "simple baseline first" principle; it may even be usable directly as a rule, with no learned model in the loop. If it predicts poorly, that is informative too: it would say the cheap analytic route to these levers does not work and they need the learned treatment.

**Open questions:**

- **Which reduction of the per-cell `r` field carries the signal?** Max, 99th percentile, fraction above a threshold, or a near-wall-restricted statistic. The model problem is 1D and uniform; real meshes are neither.
- **Does the bound survive on real meshes?** `r` is a Jacobi-type scaling argument on a model problem. Non-orthogonality, skewness and grading are not in it, and the tutorial in §9 of that document notes they produce similar symptoms.
- **`nu` or `nu_eff`?** The diffusion number should use the effective viscosity, which includes `nu_t` and is therefore not known before a solve. Whether a molecular-viscosity estimate suffices, or whether this needs the §4.5 probe, is unresolved — and is the main threat to the "no solve required" claim.
- **Does it interact with the GAMG settings already being tuned?** Corrector counts change how many pressure solves happen and how converged each needs to be, which plausibly moves the optimal GAMG configuration. If so, this is another instance of the §6 non-independence problem rather than a separable lever.
- **Is `r` better used as a feature or as a constraint?** It could enter the context vector, or it could prune the candidate menu — ruling out `nOuterCorrectors 1` when `r` is high, for instance — which would also help with the §12 candidate-enumeration problem.

## 5. Major causes of computation time

Roughly ordered by typical impact. The system should reason about all of these, not just linear-solver settings.

1. **Domain decomposition and parallel efficiency** — see §6. Load imbalance and communication can dominate everything else on complex geometries.
2. **Linear solver and preconditioner settings** — GAMG vs PCG/PBiCGStab, smoother, sweeps, agglomeration, coarsening ratio, `nCellsInCoarsestLevel`, cache agglomeration. The pressure equation is usually the bulk of the cost.
3. **Convergence tolerances** — absolute vs relative per field, and how they interact with outer-loop convergence. Over-tight inner tolerances are a common and expensive mistake.
4. **Outer/inner iteration structure** — PIMPLE `nOuterCorrectors`, `nCorrectors`, `nNonOrthogonalCorrectors`, residual controls, relaxation factors. Directly multiplies the number of linear solves.
5. **Time-step policy** — fixed vs adjustable, `maxCo`, `maxDeltaT`; steady-state relaxation, local time stepping. Per-step cost vs step count.
6. **Mesh size and quality** — cell count sets the floor; quality (non-orthogonality, skewness, aspect ratio) sets how many correctors and iterations are needed. A better mesh often beats any solver tuning.
7. **Discretization schemes** — order, limiters, stability/accuracy trade-offs; affects iterations-to-converge and whether the run survives at all.
8. **Turbulence modelling and near-wall treatment** — wall functions vs resolved boundary layer changes cell count by orders of magnitude; LES/DNS vs RANS is a different cost regime.
9. **Initialization / warm starts** — `potentialFoam` init, `mapFields` from a coarse or converged run, restart from a related case. Underrated, often a large win. For a **steady-state** run this is the lever with the cleanest safety profile: the converged answer is unchanged, only the path to it, so a poor choice costs iterations rather than corrupting the result. That makes the §3.1 "never worse than default" bar easier to clear here than almost anywhere else. See §4.6 — recommending the initial field itself, rather than just the initialization *method*, is an open research direction.
10. **Extra physics** — chemistry/ODE integration, Lagrangian parcels, radiation, phase change, AMR. These introduce their own load imbalance, separate from the mesh partition.
11. **I/O and write frequency** — write intervals, binary vs ASCII, compression, collated vs uncollated. On large parallel cases I/O can quietly become a leading cost.
12. **Build/runtime environment** — precision, compiler flags, MPI settings, process pinning, filesystem. Mostly out of scope, but record it: it confounds timing comparisons.

## 6. Focus problem: efficient domain decomposition

A priority target, and arguably the best-motivated one: decomposition strongly affects computation time, depends on both mesh and hardware, and is currently a *skill-and-experience* decision rather than a principled one — especially for complex geometries. Exactly the kind of expert judgement worth learning and automating.

**What must be decided:** the method (`scotch`, `metis`, `kahip`, `simple`, `hierarchical`, `multiLevel`, `structured`, `manual`), method-specific parameters (`n` and direction order for hierarchical, processor weights, constraints), the number of subdomains, and whether to preserve particular patches or regions.

**What actually drives cost:**

- **Load imbalance.** Equal cell counts per rank is only a first-order proxy. Real per-cell cost varies — chemistry, Lagrangian parcels, wall functions, AMR regions, multi-region cases. Weighted partitioning is the principled fix and is rarely done by hand.
- **Communication volume and topology.** Interface (halo) face count, neighbour ranks per rank, latency-vs-bandwidth balance. A good edge cut with many small neighbour couplings can lose to a worse cut with fewer neighbours.
- **Interaction with the linear solver.** Under-appreciated: GAMG's coarse levels communicate globally, so the partition changes the cost of the *solver settings* too. Decomposition and solver tuning are **not independent** — an argument for recommending them jointly rather than sequentially, and a genuinely interesting research angle.
- **Cells per core.** There is a sweet spot; too few and communication and startup dominate, so more cores can be slower. Core count is part of the decision, not a given.
- **Geometric and topological constraints.** Cyclic/AMI patches, baffles, multi-region (CHT) cases, thin boundary-layer cell clusters — all constrain valid partitions and are common failure sources on complex geometries.

**Why this target fits the frozen-model design unusually well:** partition quality is **cheap to evaluate without solving**. Edge cut, imbalance ratio, halo faces per rank, and neighbour count compute in seconds. That gives a free scoring function usable *at deployment* without violating §3, a strong GNN pretraining target, and a cheap proxy whose correlation with real wall-clock can be validated offline.

It is also a natural GNN problem — graph partitioning is where GNNs and RL have genuine published traction — so the §4.1 encoder is directly reusable.

**Honest caveat:** `scotch` and `metis` are strong, mature baselines. The win is unlikely to come from beating them at pure graph partitioning. It is more likely to come from **better-informed cell weighting, method and parameter selection, core-count choice, and joint optimization with solver settings** — the surrounding decisions humans currently make by feel.

## 7. Key design decisions (and why)

- **Frozen model at deployment, BO only at training time.** See §3. The product value is one-shot recommendation; search on an expensive case defeats the purpose.
- **GNN outputs an embedding, not a decision.** Welding representation to decision cannot transfer to decisions it was not trained on. Putting transfer in the embedding keeps the encoder reusable and surrogate-agnostic — the same embedding can feed a GP today and a neural surrogate later.
- **Feed explicit algebraic features alongside the graph.** Solver difficulty is a *global/spectral* property of the matrix, which local message-passing captures poorly. Even the canonical "GNN senses the matrix" work injects hand-computed features (diagonal dominance, diagonal decay, estimated condition number). Do the same rather than hoping the GNN infers conditioning.
- **Build the simple baseline first.** Hand-crafted meta-features + a transfer GP (RGPE/MTGP) is the baseline. The GNN must *earn its place* against it. (In few-shot learning, a good frozen embedding often beats fancier end-to-end schemes.)
- **Two-stage encoder training before end-to-end.** Pretrain the GNN on a cheap difficulty proxy (iteration count, partition quality, conditioning targets), freeze it, then use its embedding as context. Move to joint deep-kernel training only if the frozen embedding proves insufficient — joint GP+NN training is data-hungry and overfits easily.
- **Keep uncertainty in the model.** Required for the abstention policy in §3.1. A point-prediction regressor cannot say "I don't know," which is unacceptable without an inference-time safety net.
- **Keep the embedding low-dimensional and solve-free.** GPs degrade in high dimensions (a deep kernel with ARD tolerates a few dozen; context dims are less punishing than search dims because they are observed, not optimized over). The context must be obtainable on the expensive case **without solving it** — a GNN plus algebraic features only reads structure, which holds.

## 8. Open questions and risks (the honest part)

Load-bearing assumptions that could invalidate the approach. To be tested, not assumed:

- **Does cost-optimality transfer across the cost/scale gap at all?** Optimal GAMG and decomposition settings are scale- and topology-dependent; the *ranking* of settings by cost may not be scale-invariant (communication overhead dominates differently at 10k vs 50M cells). If the ranking does not hold across scales, transfer fails regardless of descriptor quality. **Test this first.** *(Partly tested, 2026-10-03, serial runs only, up to 112k cells: across 3 refinement levels of pitzDaily and squareBend the optimal configuration did not move beyond noise. Unstructured L1 and L2 chose the identical config; structured levels kept the same family and sweep pattern, with only the coarsest-level size drifting along a flat direction. The size of the available speedup does change with resolution: 0.86× → 0.67× on squareBend. The 50M-cell and parallel/communication regime remains untested.)*
- **Coverage / out-of-distribution.** Meta-learning interpolates within the training task distribution; it does not extrapolate. Under the frozen-model design there is no inference-time correction, so this risk is amplified. Distortion should aim *toward* the target regime, not toward maximal "badness" — pathologies that never occur in real high-quality meshes waste capacity and mislead. *(Measured 2026-10-03: random interior-point jitter does **not** move the GAMG optimum, so it adds generation cost without label diversity, and it is dropped from the pipeline. Without frozen near-wall layers it also breaks convergence, and on tet meshes it only re-rolls which configs diverge. Coverage has to come from genuinely different geometries and mesh types instead.)*
- **Objective portability.** Wall-clock is hardware- and decomposition-dependent; training on raw wall-clock risks learning cluster noise. Normalize to something portable (iterations-to-convergence, time-per-timestep at fixed core count) and keep hardware in the context.
- **Zero-shot accuracy may simply be insufficient.** The honest failure mode: the model captures only a small fraction of the achievable speedup without search. Measure this explicitly (§9) rather than discovering it late. A partial result — "captures X% of oracle gain, never worse than default" — is still publishable and useful.
- **Surrogate choice is a data trade-off.** A GP is sample-efficient with calibrated uncertainty but scales poorly. Neural surrogates (Neural Processes, PFNs) remove the dimensionality wall but need many meta-training tasks and give approximate, possibly miscalibrated uncertainty — which directly undermines the abstention policy. Plan: **start GP/deep-kernel; revisit only if corpus size demands it.** *(Update: the first implementation — `research/mesh_using_GNN/gamg_surrogate_test/` — uses a **neural cost regressor** over the joint `(c, x)` space instead, because every BO trial then becomes a training row rather than a whole campaign collapsing to one label. The calibration concern above stands and is why uncertainty estimation is planned from the start; see that folder's `cost_regressor_design.md`.)*
- **The initial field may not move cost enough to matter (§4.6).** If iteration count is largely insensitive to the initial state on a fixed mesh, the field-recommendation branch collapses entirely. Cheap to find out, and worth finding out early. **The converse is a live risk too:** if the field *does* move cost a lot, then every cost label collected without recording the initial state is confounded — two runs of the same case with the same settings but different starting fields are not the same data point. Decide what to record before generating labels at scale, not after. *(First data point, 2026-10-03, steady pitzDaily: a potentialFoam initial field needed **more** SIMPLE iterations than the uniform start (938 vs 794), and did not move the GAMG optimum.)*
- **A low-order flow prediction may be a narrow or empty target (§4.7).** The hope is a prediction cheap enough to sit inside §3 but accurate enough to rank configurations correctly. If ranking quality turns out to require near-solve accuracy, there is no useful middle ground — the approach collapses into surrogate CFD and loses the justification for being cheap. Test explicitly on *predicted-vs-true ranking of configurations*, not on field error; the two can diverge sharply, and field error is the wrong thing to optimize.
- **Data generation is the main bottleneck.** Labels are not free: each training case needs a BO campaign. Cheap cases make this feasible, but GNNs are data-hungry, so there is tension between task count and per-task label cost. Distorted meshes will sometimes diverge, producing censored labels — plan for missing data. *(Measured 2026-10-03: varying one case does not create distinct optima. Refinement, jitter, Re ×2/×½, grading ×3/×⅓ and the initial field all leave the optimal config in place and only shift the cost scale. Distinct data points came from changing the mesh type on the same geometry, and from changing the geometry. So budget goes to new geometries and to re-meshing with different meshers. Unstructured meshes also need prism layers, and different solver settings from the tutorials, to converge at all. The coarse end of an unstructured refinement ladder fails first.)* *(Measured 2026-10-04, 8-way campaigns, confirmation pending: **boundary conditions are not a source of new data points either.**
- On pitzDaily, inlet speed alone, ×0.1 to ×10 steady and ×0.1 to ×5 transient, never moved the optimum. It was always DIC/FDIC with few sweeps.
- On the micro-channel nominal shape, inlet mass flow ×0.091 to ×3.47 did not move it either.
- Flow rate changes the size of the gain, and can change how strongly a geometry prefers a family: on case125, DIC went from 27% behind the best to 4% behind at a lower ṁ. It did not reverse the winner.
- Shapes of one geometry family *do* have different optima (§12). So new data points come from new geometries.)*
- **Timing labels are noisy, and the BO "best" is biased.** With 14 concurrent serial jobs, a single pressure-solve timing had 5–7% noise (1% on an idle machine). That resolves the smoother family, but often not the single best config. A campaign's minimum over ~90 noisy runs is biased low (winner's curse): on the same data it made every optimum look 13–21% worse on other meshes. Labels for transfer comparisons need fresh, repeated runs, or a quiet machine. This bears on the label quality of every BO-generated corpus.

## 9. Evaluation and first experiment

### 9.1 How success is measured

The frozen-model design makes evaluation crisp. For held-out cases, compare the zero-shot recommendation against:

- **(a) OpenFOAM defaults** — the floor. Must never be worse (§3.1).
- **(b) Expert hand-tuning** — the practical bar.
- **(c) The full-BO oracle** — the ceiling. Report what fraction of achievable speedup is captured with no search.

Report abstention rate alongside accuracy: a model that abstains often but is reliable when it commits may be more useful than a bolder, worse one.

### 9.2 De-risking experiment (do this first)

Before building the pipeline, test the core transfer assumption cheaply:

1. Pick a handful of cheap cases plus one medium case.
2. Run BO on all of them for optimal settings and cost landscapes.
3. Measure: does the cheap-case optimum transfer to the medium case? Does the cost-ranking of settings correlate across scales? Do cases close in descriptor/embedding space have correlated cost landscapes?
4. While the cases are already instrumented, measure the §4.6 question in the same pass: initialize one case several ways and count iterations to convergence. This answers both whether the initial state moves cost at all, and whether that effect transfers across the cheap→expensive gap. It plausibly transfers *better* than GAMG settings do — coarse flow structure is more scale-invariant than communication cost — which would make it the stronger transfer story of the two. Cheap to bolt onto this experiment; expensive to retrofit later.
5. Also while instrumented, test the §4.8 question: compute the static `r` distribution for each case, sweep `(maxCo, nCorrectors, nOuterCorrectors)`, and check whether the measured optimum is predicted by `r` better than by cell count or mean non-orthogonality. This needs no BO and no model — a mesh calculation plus a parameter sweep — and it targets levers §5 ranks above the GAMG settings currently tuned. A positive result gives a strong hand-crafted baseline; a negative one rules out the cheap analytic route to those levers.

Weak correlation means the thesis needs rethinking — learned cheaply, before months of investment. Strong correlation de-risks the hard part. **Fail fast on the assumption, not the implementation.**

## 10. Positioning / related work

The mechanisms are largely borrowed; the intended contribution is the **application to OpenFOAM** — specifically *zero-shot, cross-case recommendation of solver and decomposition configuration, with cheap→expensive generalization*. Honest positioning:

- **Per-instance algorithm configuration / algorithm selection** (SATzilla and successors) — the deployment pattern this project follows. Established idea; the novelty is the CFD instantiation.
- **BO for OpenFOAM solver settings already exists** (single-case: GAMG tuning work, SmartSim/OpenFOAM BO over ensembles, Trieste-driven design optimization). The gap is transfer across cases and zero-shot deployment, not BO-for-OpenFOAM.
- **GNN-based selection of solver + preconditioner from the problem graph** — Tang, Zhang & Chen, "Graph Neural Networks for Selection of Preconditioners and Krylov Solvers" (NeurIPS 2022 GLFrontiers workshop). Closest precedent for "GNN senses the matrix," but outputs a *classification* over a fixed menu of 33 PETSc combos, trains and tests within one size regime, and has **no** cheap→expensive transfer.
- **GNNs that *are* the preconditioner** (learning ILU/AMG operators directly) — a distinct thread. This project is primarily in the *selection/tuning* branch, and learned preconditioners and learned solve operators remain **out of scope**. There is now one deliberate, named exception: **initial-field generation (§4.6)**, which does emit numerical field values and so crosses the boundary as originally drawn. The distinction being claimed is that the target is a *coarse starting guess the solver then refines*, not a replacement for the solve — the solver still runs to convergence and still owns the answer.
- **GNN surrogate CFD** (MeshGraphNet, FNO and successors) — machinery a field generator under §4.6 would borrow directly. If that direction is pursued, this becomes prior art the project has to position against, and the positioning rests on the distinction above: predicting a *cheap approximate starting point* is a much lower bar than predicting the solution, and is evaluated on iterations saved rather than on field accuracy. Not yet a commitment — see §4.6. **§4.7's one-shot coarse-flow-prediction idea borrows the same machinery again**, with the same positioning claim in a different place in the pipeline: the prediction is evaluated on whether it improves configuration ranking, never on field accuracy, and its output is a recommended configuration rather than a flow field. The rollout mode of §4.7 sits much closer to this prior art and would need a correspondingly stronger positioning argument.
- **Graph partitioning with GNNs/RL** — relevant prior art for §6; note `scotch`/`metis` as the real baselines.
- **Transfer-learning BO for engineering design** (aircraft design, ensemble-of-surrogates, PLS for heterogeneous spaces) — transfers across *design/shape* problems, not solver numerics. Different transferability structure.
- **Foundational machinery:** contextual BO (Krause & Ong, 2011); deep kernel learning (Wilson et al., 2016); transfer/meta BO (RGPE, MTGP, ABLR); Neural Processes and PFNs for the neural-surrogate route.

## 11. Vocabulary

Context (`c`) vs. decision variables (`x`); per-instance algorithm configuration; task distribution; meta-train/meta-test; warm-start; deep kernel; amortized surrogate; abstention/fallback; multi-fidelity.

## 12. Status

Early / exploratory. Name and framing settled; deployment contract settled (frozen model, no inference-time BO); architecture sketched. The core transfer assumption is now **partly tested**, at small scale and serial only. See below and §8.

**Refinement / perturbation study (2026-10-02/03, `research/mesh_using_GNN/refinement_study/report.md`).**
- **Setup:**
  - pitzDaily and squareBend, steady `simpleFoam`;
  - structured and unstructured meshes at up to 3 refinement levels, plus jitter, Re, grading and initial-field variants;
  - one Ax BO campaign per mesh, over the 6-parameter GAMG space of `JanisGeise/BayesOpt_solverSettings`, with relTol excluded;
  - verdicts from repeated confirmation runs.
- **Result:** perturbing one case does not move the GAMG optimum; mesh type and geometry do (§4.1, §8).
- **Pipeline consequences:**
  - jitter dropped;
  - refinement kept only as a cell-count axis;
  - data diversity to come from geometries and meshers.
- **Side results:**
  - relTol is the largest single lever (0.52× alone on pitzDaily), but needs an accuracy gate before it can be searched;
  - tet + prism-layer meshes sit on the edge of stability, where the GAMG setting decides convergence.

**Geometry-family, mass-flow and BC studies (2026-10-03/04: `research/mesh_using_GNN/family_study/README.md`, `research/mesh_using_GNN/bc_study/README.md`).** All are 8-way BO campaigns, so these are candidate optima pending a low-concurrency confirmation pass.
- **Micro-channel thermalShell family** (`buoyantPimpleFoam`, `p_rgh`, r0.5 meshes, t = 0–1 s). The 4 shapes have different optima:
  - nominal and extreme: DIC family, 8% available;
  - case125: nonBlockingGaussSeidel, 26%, with DIC 27% behind;
  - case1: FDIC with 7–9 finest sweeps, 32%.
- **Mass flow does not explain this.** On the nominal shape, ṁ ×0.091–×3.47 kept the same DIC optimum. case125 at a lower ṁ still preferred the GaussSeidel family, by a smaller margin.
- **pitzDaily inlet-BC study:** inlet speed ×0.1–×10 (steady) and ×0.1–×5 (transient) never moved the optimum. Transient ×10 was infeasible: the impulsive start blows up the tutorial's PISO loop. The two oscillating-inlet variants were stopped unfinished.
- **Method lessons:**
  - running 8 jobs at once slows each run ~2.2× *and* changes relative costs, so verdicts need low-concurrency confirmation;
  - stock `maxPre/PostSweeps 4` vs the search space's 10 gives different configs, so the GP must only see exact in-space points (`family_study/ax_batch.py`);
  - campaigns longer than ~2 h run as systemd user units, because tmux is not installed and agent background tasks stop at 2 h.

**Data-generation policy (agreed 2026-10-04; follows from the studies above).** Vary only what has been shown to move the GAMG optimum: **geometry** and **mesh type**.
- **Per geometry, build a structured mesh and an unstructured one, at the coarsest level that converges.**
  - Unstructured meshes need prism boundary layers, and sometimes non-tutorial solver settings, to converge.
  - Tet + prism meshes sit at the edge of stability, so expect some configs to fail. Those failures are data, not errors.
- **Get new geometries cheaply from parametric families** (one mesher, many shapes, as with the micro-channel), plus varied tutorials.
- **Do not spend the budget on:** refinement ladders beyond what the model needs as a cell-count axis, jitter, grading, initial-field variants, viscosity/Re variants, or inlet-speed / mass-flow variants. They give near-duplicate landscapes that only rescale the gain.
- **Untested, worth one quick test each before adopting:**
  - polyhedral meshes (`polyDualMesh`, a different connectivity / degree);
  - snappyHexMesh hex-dominant meshes;
  - boundary-layer settings (layer count, first-cell height);
  - which patches fix pressure, e.g. a closed domain vs a fixed-p outlet. This acts on the pressure matrix directly, unlike the velocity BCs tested;
  - a compressible or buoyant solver on a familiar geometry.

**What exists as of now.** One lever runs end to end: a GAMG cost regressor over the pressure matrix graph, trained on 618 BO trials across 3 base cases, deployed frozen behind an argmin with the §3.1 default floor. A natural-language front-end dispatches to it (`src/harness/`), with §3 enforced by cost tiers rather than prompt text. The `research/mesh_using_GNN/gamg_surrogate_test/` folder is explicit that this is a **mechanism test**, not production: the checkpoint has no held-out base case, and the honest reading is "the mechanism works on n=3" rather than "the approach is validated".

**Planned change to the training objective (agreed 2026-10-04, not implemented).** The current regressor fits each trial's `log(rel_cost)` with squared error. The replacement keeps the same network, which outputs one score per (case, config), but trains it with a **listwise ranking loss**:
- a softmax over each case's BO trials is matched to a target built from the measured costs, `p ∝ exp(−log(rel_cost)/τ)`;
- every trial still contributes, case-level offsets cancel, and configs that are tied within noise share probability.

Configs remain continuous numeric inputs, so nothing is discretised. At inference the best whole config is recommended by score, and probabilities over a balanced candidate set can be added up into per-parameter views (e.g. `P(smoother = FDIC)`). Per-parameter argmaxes must never be combined into a config, because the knobs interact. Details and cautions: `cost_regressor_design.md`, "Training objective". It is to be compared against the current regressor on the same leave-one-case-out split before switching.

**Two gaps that bear on §3 and §3.1 specifically, both open:**

- **No uncertainty estimate.** §3.1 makes abstention mandatory, and §7 argues for keeping a calibrated posterior precisely so high variance can drive it. The shipped regressor is a point predictor, so the only abstention signal is the crude one — "predicted no better than the default". The candidate menu is kept deliberately small as a stand-in (it stops the argmin reaching far-extrapolation corners), which is a containment measure, not a solution. This is the single highest-value next piece of modelling work.
- **The candidate menu does not scale.** Inference enumerates 50 of ~18,000 discrete configs, freezing six knobs that BO *did* explore during training. As the parameter set and corpus grow, a fixed menu stops being viable — and the replacement is not a search algorithm but the uncertainty above: with a pessimistic bound to minimize, cheap random sampling plus local refinement suffices, because surrogate evaluation is microseconds and batched. BO over the surrogate would be the wrong tool (it optimizes for sample efficiency against an oracle that is already free, and its acquisition function is an exploit-finder without calibrated uncertainty).

Sketched but untested directions, in rough order of how settled they are: the GNN mesh encoder (§4.1), efficient domain decomposition (§6), the **splitting factor `r` as a context feature (§4.8)** — the cheapest to falsify, since it needs only a mesh calculation and a parameter sweep — and **initial-field recommendation (§4.6)**, the newest and least resolved. §4.6 is recorded as an idea with open questions, not a design; its structure, its output rank, and even whether the effect it depends on exists are all still to be established.
