# GAMG surrogate mechanism test

> **⚠️ ARCHITECTURE SUPERSEDED.** The classifier design described in the
> rest of this file has been replaced by a **neural cost regressor** —
> configuration moves from being the output index to being a model *input*,
> so every BO trial becomes a training row instead of 200 trials collapsing
> to a single label. **Read `cost_regressor_design.md` first**; it explains
> why, how inference works, and how a classifier remains reachable from the
> regressor at any time (one route is free).
>
> Everything below about the **matrix dump, graph construction, node/edge
> features, physics scalars and distortion** is unaffected and still
> current. Only the *head* on top of the encoder changed. Sections
> discussing "the classifier", the fixed menu, and the majority baseline
> should be read as describing one reachable configuration of the regressor
> rather than the primary design.

> **Consumed by `src/accelfoam_tools/`.** `deploy/model.pt` and
> `scripts/predict.py::recommend()` are now called by the `recommend_gamg`
> tool, which is in turn driven by the chat front-end in `src/harness/`.
> Two constraints that live here are relied on there and should not be
> changed without checking the caller: `recommend()` requires a
> `pMatrixDump/` **and** an `accelfoam_provenance.json`, and the corpus is
> generated at a single fixed `tolerance`/`relTol` — a case with different
> values is not comparable, and the tool warns rather than silently
> rewriting them.

**Status: first trained cost regressor, first positive result.** Dataset
assembly (`build_dataset.py`, joining the 618-row BO campaign to per-case
graphs), a fixed-config baseline (`baselines.py`), and a hand-rolled
edge-conditioned GNN cost regressor (`model.py` + `train.py`), evaluated
leave-one-case-out. Headline: on squareBend — the case where the
fixed-config baseline captures only **8%** of available speedup — the
regressor captures **96%**, with zero `CLAUDE.md` §3.1 floor violations.
**See `model_report.md` for the full account; read it before `TODO.md`.**

This is not yet conclusive: with only 3 base cases (1 of them 3D), the
result cannot distinguish "the matrix helped" from "the `is_3d` scalar bit
helped" — getting a second 3D case is the next step (`TODO.md`).

**→ See `TODO.md` for exactly what's next and every known open gap** — read
that first when picking this up after a context reset.

Earlier milestones: the 618-solve BO campaign (`bo_campaign_report.md`)
across 3 geometries confirmed real, substantial case-specific structure
(33-81% pressure-solve speedups, different winning smoother families per
case) — the strongest evidence for the project premise before the model
existed. Step 0 (matrix-dump validation on pitzDaily 2D + squareBend 3D,
see `step0_report.md`) found and fixed a real bug in the dump tool and
established that `alpha` (the Tang node feature) is a boundary-adjacency
signal, not a conditioning signal. `scale_invariance_report.md` and
`geom_variation_report.md` cover the earlier, smaller hand-picked-menu
sweeps that motivated switching to BO.

## What this is

A test of whether a GNN can look at an OpenFOAM pressure (pEqn) matrix and
recommend good GAMG solver settings for that case, **zero-shot** — with no
search on the user's case.

This is a **mechanism test**, not a production component of AccelFOAM. It
exists to answer one falsifiable question before any larger architecture is
committed to:

> Can a GNN-based model over the pEqn matrix beat "always recommend the
> single most frequently-winning config" (the majority baseline)?

If it can't, the matrix-graph approach has learned nothing case-specific and
the idea needs rethinking. If it can, that's evidence the mechanism works
and later work can build on it — but the final AccelFOAM architecture may
still differ from this test.

**Relationship to `CLAUDE.md` §7 (updated):** the original classifier
framing deliberately deviated from §7's "GNN embedding + surrogate over the
joint `(c, x)` space" design. The cost regressor **returns to** that design
(with a neural surrogate rather than a GP), so this test is no longer in
tension with §7 — see `cost_regressor_design.md`.

## Reference paper

Tang, Zhang, Chen, *"Graph Neural Networks for Selection of Preconditioners
and Krylov Solvers"*, NeurIPS 2022 GLFrontiers Workshop. Already named in
`CLAUDE.md` §10 as the closest published precedent to this project, with the
caveat that it classifies over a fixed menu of 33 PETSc combos, trains/tests
within one size regime, and has no cheap→expensive transfer. This test ports
their setup onto OpenFOAM's pEqn matrix and GAMG's parameter space, and does
**not** attempt cheap→expensive transfer either — that's future work.

## How this maps onto the paper

| Paper | This test |
|---|---|
| Input: arbitrary SuiteSparse sparse matrix as a graph | The OpenFOAM pressure (pEqn) matrix as a graph |
| Nodes = matrix indices, edges = off-diagonal nonzeros (value as edge feature), diagonal = self-loop | Same, built from a dumped `lduMatrix` |
| Node feature: `alpha_i = |A_ii| / sum_j |A_ij|`, mapped to `alpha/(alpha+1)` | Same, **plus** BC-type one-hot + `U_bc` magnitude (see `input_map.md` — this is a deliberate addition, not in the paper) |
| Label: multi-label over 33 fixed solver+preconditioner combos | Multi-label (or single-label to start) over a fixed, small menu of GAMG configs — see `gamg_parameter_space.md` |
| Model: graph-conv path + scalar-feature path, merged by MLP | Same two-path architecture (see below) — unlike the paper's 33-way general solver menu, our scalar path carries incompressible-flow physics (Reynolds number, `nu`) rather than generic matrix statistics |
| Baseline: traditional ML, NDCG | Majority-config baseline is the headline comparison here |

## Why the classifier, not the BO/GP design in CLAUDE.md §7

`CLAUDE.md` §7 specifies GNN-embedding + GP surrogate, with BO used
**offline only** to generate training labels (§3 permits no search at
deployment). During design discussion for this test, the following objection
was raised and is the actual reason the design here differs from §7:

> Iteration count (or any solve-cost metric) depends on the solver settings
> `x`, not just the case `c`. So "train the GNN to predict iteration count"
> is ill-posed — the same mesh with different GAMG settings gives different
> iteration counts, and nothing says which one the GNN should predict.

The classifier design resolves this **structurally**: the GAMG configuration
becomes the **output index**, not an input, so the model's target provably
cannot depend on `x`. This is exactly what the Tang et al. paper does — they
classify over a fixed menu rather than regressing on a target that would
depend on the omitted solver choice.

**Cost of this design, recorded so it isn't forgotten:** it welds
representation to decision, which `CLAUDE.md` §7 explicitly warns against
(*"cannot transfer to decisions it was not trained on"*). A fixed menu
cannot extrapolate to a GAMG config that isn't enumerated, and there is no
GP-style calibrated uncertainty to drive `CLAUDE.md` §3.1's mandatory
abstention policy — see "Abstention" below.

## The input: pressure matrix at the initial field, not the mesh

The graph is built from the pEqn matrix **as assembled at t=0** (first
non-orthogonal-corrector pass, before any time stepping), not from mesh
geometry alone, and not from any later, time-varying snapshot. Full
rationale — including why a zero-init ("dead start") field still carries
real information, verified against `simpleFoam/pEqn.H` — is in
`input_map.md`.

Short version: `pEqn = fvm::laplacian(rAtU, p) == fvc::div(phiHbyA)`. The
`fvm::laplacian` term *is* the matrix; the flux/velocity term is explicit
(RHS only). So **pressure boundary conditions are in the matrix**
(`fixedValue` alters the diagonal; `zeroGradient` drops out) but **velocity
boundary conditions are not** (they only ever reach the RHS, and `rAtU` is
near-constant when `U = 0` everywhere). This is why boundary-condition type
and the inlet velocity magnitude are added as **node features** on the same
graph rather than requiring a second network — see `input_map.md` for the
full argument (including why a separate velocity GNN was considered and
rejected).

## Architecture

Two paths, merged by an MLP, both feeding one classifier head:

```
pressure-matrix graph (nodes: alpha/(alpha+1), BC one-hot, U_bc magnitude;
                        edges: A_ij)
        |
       GNN (5 conv layers)
        |
   pooled embedding ------------------+
                                       |--> MLP --> sigmoid over N_configs
physics scalars (log Re, log nu,      |
 2D/3D flag, nCells) --> MLP ---------+
```

Graph-only, scalars-only, and both-paths are trained and compared
(ablation) — see the plan's Step 4. If scalars-only matches both-paths, the
matrix contributed nothing and that is itself the headline finding.

## Scope

Incompressible, steady, serial, single-region only (`simpleFoam`). A
deliberate simplification — see `input_map.md`, "Scope: incompressible
only" — not a shortcut. General-purpose (compressible/multiphase/reacting,
parallel decomposition, transient) is explicitly out of scope for this test.

## Execution hold

**The user's cores are occupied.** Every OpenFOAM solver run (including
`simpleFoamDump` itself once compiled) requires an explicit go-ahead before
being executed. Building, compiling, and reading/parsing existing files does
not. See the plan file's "EXECUTION HOLD" section for the exact boundary.

## Contents

| File / dir | Purpose | Status |
|---|---|---|
| **`model_report.md`** | **Dataset join + baselines + first trained model, with results** | **read this first** |
| `cost_regressor_design.md` | The architecture — why the classifier was superseded, inference strategy and its pitfalls, regressor→classifier routes, campaign design | done |
| `bo_campaign_report.md` | The 618-row BO campaign this dataset is built from | done |
| `gamg_parameter_space.md` | Full GAMG parameter map (source-verified, OpenFOAM 2406) | done |
| `input_map.md` | Full graph + scalar input contract, with rationale | done |
| `step0_report.md` | Dump-tool validation report | done (pitzDaily 2D + squareBend 3D) |
| `solver/simpleFoamDump/` | Custom solver: `-dumpPMatrix` dumps pEqn and exits; otherwise identical to stock `simpleFoam` | done; used for all 3 base cases' graphs |
| `scripts/parse_pmatrix.py` | Reads `pMatrixDump/` text output into numpy; `alpha()`, scipy CSR round-trip | done, unit-tested |
| `scripts/parse_case_bc.py` | Parses `polyMesh/boundary` + `0/U`,`0/p` into per-cell BC node features | done, unit-tested |
| `scripts/parse_case_scalars.py` | Extracts `nu`, Reynolds number (inlet/freestream/excluded fallback chain — note: `L` is currently a placeholder, see `model_report.md` §1), 2D/3D flag, cell/face counts | done, unit-tested |
| `scripts/build_dataset.py` | Joins per-case graphs to the 618-row campaign; writes `data/dataset/` | **done** |
| `scripts/baselines.py` | Fixed-config leave-one-case-out baseline (`captured_fraction`) | **done** |
| `scripts/model.py` | Hand-rolled edge-conditioned GNN + scalar/config MLPs, no PyG | **done** |
| `scripts/train.py` | Leave-one-case-out training + graph/scalars/both ablation | **done, first run in `results/model_eval.json`** |
| `distortion.md` | Distortion mechanisms + the (narrow) exclusion rules | done |
| `scripts/jitter_mesh.py` | Interior-point random perturbation, boundary frozen; the only axis reaching non-orthogonality | done, unit-tested |
| `scripts/grade_mesh.py` | Scales `expansionRatio` in `blockMeshDict`; geometry + cell count provably preserved | done |
| `data/dataset/` | Assembled graphs + joined rows (gitignored, regenerable via `build_dataset.py`) | done |
| `results/baselines.json`, `results/model_eval.json` | Baseline and model numbers behind `model_report.md` | done |
| `scripts/train_deployable.py`, `scripts/predict.py`, `deploy/model.pt` | A loadable checkpoint (all 3 cases, none held out) + inference CLI | **stopgap, see `TODO.md`** |

**Note on testing so far:** the parsers were unit-tested against synthetic
fixtures before any real run. Step 0 has since run for real on pitzDaily
(2D) under a hard 6-core cap, and caught a genuine implementation bug (see
"Key finding" below) that the synthetic fixtures could not have revealed,
since they did not model OpenFOAM's internalCoeffs/boundaryCoeffs split.
