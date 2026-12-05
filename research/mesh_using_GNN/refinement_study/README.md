# Test 1: does mesh refinement move the optimal GAMG configuration?

**Status: pipeline built and dry-run tested; no solver has been run.**

This is the first of a sequence of independent tests that must come *before* the
GNN input features are chosen. A feature only needs to be invariant under
refinement if the optimum is invariant, and it has to respond if the optimum
responds, so we measure the optimum first. No GNN is involved here.

## Why the matrix alone cannot be the whole story

Pressure-solve cost factors as

> **cost = (number of p solves) × (GAMG iterations per solve) × (time per iteration)**

and the factors depend on different things
(`research/solver_background/pressure_matrix_formation.md` §8–11):

| channel | set by | in the t0 pressure matrix? |
|---|---|---|
| convergence rate per V-cycle | coefficient anisotropy, near-null mode | yes |
| coarse-hierarchy quality | `faceAreaPair` agglomerates on **face-area geometry**, not on `A` | partly |
| how far the residual must drop | RHS, initial guess, `tolerance` / `relTol` | no |
| number of p solves | outer iterations to convergence | no |
| cost per iteration | smoother type, nnz and degree, number of levels, memory, hardware | size and degree only |

The condition number is not enough on its own: §10.4 of that document shows κ
flat while iteration counts move. The analysis below splits every cost change
across these channels, so the result says *which* channel refinement acts
through. That in turn determines what the features have to encode.

## Design

**Meshes: 2 geometries × 2 families × 3 levels.** Within a geometry, `0/`,
`constant/` and `system/` are byte-identical, so only the mesh differs.

| geometry | struct (blockMesh, `refine_mesh.py`) | unstruct (`gmsh_mesh.py`) |
|---|---|---|
| pitzDaily, 2D, RAS | factors 0.5 / 1 / 2 → ≈3k / 12k / 49k hex | triangles extruded to prisms, cell count matched per level |
| squareBend, 3D, RAS | factors 0.5 / 0.75 / 1 → 14k / 47k / 112k hex | tetrahedra, cell count matched per level |

The two families differ in size *distribution* as well as cell type. The
structured pitzDaily is graded; the gmsh version gets a wall-distance size field
(finest at the walls, 0.4× the core size), which follows the same intent but
does not reproduce it exactly. `data/meshes.json` records checkMesh
quality for every mesh so this can be taken into account when reading results.

**Normalizations applied to both templates** (`prepare_refinement_study.py`):
`residualControl` (pitzDaily's own values p 1e-2, U/k/ε 1e-3, added to
squareBend, which ships without one), `endTime 5000`, and fields written only
at the end so disk I/O stays out of the timing.

**GAMG space.** This is the full parameter set Tanuj specified
(`gamg_config_full.py`):

| parameter | searched range | default (= stock run) |
|---|---|---|
| smoother | GaussSeidel, symGaussSeidel, DIC, DICGaussSeidel, FDIC | GaussSeidel |
| tolerance | 1e-8 – 1e-4 (log) | the case's own |
| relTol | 1e-3 – 0.5 (log) | the case's own |
| cacheAgglomeration | bool | true |
| nCellsInCoarsestLevel | 2 – 1000 (log) | 10 |
| nPreSweeps / preSweepsLevelMultiplier / maxPreSweeps | 0–4 / 0–2 / 1–8 | 0 / 1 / 4 |
| nPostSweeps / postSweepsLevelMultiplier / maxPostSweeps | 0–4 / 0–2 / 1–8 | 2 / 1 / 4 |
| nFinestSweeps | 1–4 | 2 |
| interpolateCorrection, scaleCorrection, directSolveCoarsest | bool | false, matrix.symmetric(), false |
| coarsestLevelCorr solver / preconditioner / tolerance / relTol, only when not directSolveCoarsest | PCG, PBiCGStab / DIC, FDIC, diagonal, none / 1e-10–1e-4 / 1e-4–0.5 | absent → PCG + DIC with p's tolerance and relTol |
| processorAgglomerator | **not searched**: only read when nProcs > 1 (`GAMGAgglomeration.C:257`); the study is serial | absent |
| pFinal | `{ $p; relTol 0; }` always written; simpleFoam does not use it | |

The sweep counts per level are `min(nX + multiplier·level, maxX)`
(`GAMGSolverSolve.C:222`). `agglomerator` and `mergeLevels` are not in the
specified set, so they stay at their defaults (faceAreaPair, 1).

**Cost = total `ExecutionTime` to residualControl convergence.** A run that
does not converge counts as failed. Pressure-solve time alone is not a valid
cost once `relTol` / `tolerance` are searched: a loose relTol is cheaper per
call and pushes work into extra outer iterations and U/k/ε solves. Pressure
time, calls and GAMG iterations are still recorded, for the channel
decomposition.

**Per mesh (stage 1, `bo_campaign.py --space full`):** 6 anchors, 4 extra
default runs (the noise floor), a 30-config Latin-hypercube panel identical
on all 12 meshes (`panel.json`, needed for rank correlations), 150 TPE trials
(40 random start-up trials), and a default re-run every 25 trials to check for
drift.
**Stage 2 (`cross_eval.py`):** each mesh's top-3 configs are run on every other
mesh of its geometry, both families included, to measure transfer regret
directly.

**Compute:** serial runs, **at most 4 cores in total**. There is one worker per core
(`taskset`), and jobs are ordered largest mesh first
(`run_refinement_study.py`).

## Analysis (`analyse_refinement.py` → `results/analysis.md`)

1. **Q1: does the optimum move?** Transfer regret for every mesh pair: the
   fraction of the target's available speedup lost by using the source mesh's
   optimum instead.
2. **Q2: does the ranking move?** Spearman and Kendall correlation, and top-5
   overlap, on the panel.
3. **Q3: how does it move?** The configs within 2σ of noise of each mesh's
   best (smoother mix, `nCellsInCoarsestLevel`, relTol, share of direct
   coarsest solves), and PED-ANOVA importance per mesh.
4. **Q4: which channel moves it?** An exact log decomposition of pressure
   time into SIMPLE iterations × GAMG iterations per call × time per GAMG
   iteration, compared between levels.
5. **Q5: structured vs unstructured.** Q1–Q4 per family, with Q1 also
   covering cross-family pairs.

How the answer feeds into feature choice:

| outcome | implication for the GNN input |
|---|---|
| optimum invariant under refinement | features must be resolution-invariant (Jacobi-scaled coefficients, mean or quantile pooling, not sum pooling) |
| optimum shifts smoothly with nCells, the same way in both families | an explicit `log nCells` scalar is enough |
| shift differs between families | features must encode mesh type and hierarchy quality (degree distribution, cell types, face-area weights, anisotropy) |
| shift lives in time per iteration | a size/memory effect, which belongs in the scalars, not the matrix features |

## Test 2: does mesh-point perturbation (jitter) move the optimum?

**Why it is tested.** `jitter_mesh.py` is the non-orthogonality axis of the data
pipeline (`distortion.md`). If perturbing points does not move the GAMG optimum,
it adds generation cost without adding label signal, so it should be **removed
from the pipeline**. The prior expectation is a small effect. Non-orthogonality
does not enter `A` (`pressure_matrix_formation.md` §5.3), and with
`nNonOrthogonalCorrectors 0` it reaches the solve only through the explicit
source term, the `|Sf|/d` coefficients and the agglomeration weights. That is
an expectation to test, not something to assume.

**Meshes.** The four L1 meshes (2 geometries × 2 families) are perturbed with
`jitter_mesh --mode minedge`: each interior point moves by up to eps × the
*shortest* edge touching it. In 2D the twins on the two `empty` planes move
together. Three variants are built per mesh: eps 0.1 seed 1, eps 0.2 seed 1,
and eps 0.2 seed 2. The seed-2 variant is a replicate that runs the panel only;
it is the noise reference for what "same magnitude, different random draw"
does on its own.

Two fixes to `jitter_mesh.py` were needed first. Both are recorded in its code:

- **2D twist.** Twins on the two `empty` planes had independent displacements,
  which twisted each one-cell-thick column. That is a 3D pathology, not 2D
  non-orthogonality. The step0 jitter numbers predate this fix.
- **`local` mode inverted cells.** It scales by the *mean* edge length. At
  eps 0.1 it inverted face pyramids on the graded pitzDaily and the tet
  squareBend, and barely touched the other two meshes, so the same eps meant
  very different damage. `minedge` fixes that. `local` is kept unchanged so
  older variants stay reproducible.

**Validity rule, fixed in advance.** A mesh with inverted cells is not a valid
discretization (`distortion.md`'s hard floor). For each requested eps, the
largest eps ≤ the request (in steps of 0.05) at which *every* seed gives no
inverted cells is used. Only the squareBend tet mesh was affected: eps 0.2 and
0.15 both inverted cells, so its "high" level is eps 0.1 and that family has
one magnitude plus a replicate. Tets tolerate far less perturbation, which is
itself a finding about the pipeline. `data/meshes.json` records the requested
and the used eps.

| L1 mesh | avg non-orthogonality (°): base → eps 0.1 → eps 0.2 |
|---|---|
| pitzDaily struct | 1.63 → 4.20 → 7.95 |
| pitzDaily unstruct | 4.15 → 6.37 → 10.57 |
| squareBend struct | 0.04 → 4.02 → 8.13 |
| squareBend unstruct | 21.14 → 21.89 → (eps 0.1 only) |

The tet row matters for interpretation. A Delaunay tet mesh is already strongly
non-orthogonal, and the largest perturbation it survives without inverting
cells adds less than 1°. If its optimum does not move, that says little about
jitter in general; it says that jitter has almost nothing to act on there.

**Decision rule, fixed before any data** (`analyse_refinement.py`, Q6). Jitter
has *no effect* on a (geometry, family) if, for every variant, both of these
hold:

1. the base optimum's regret on the variant is within the noise band
   (2σ / (1 − best), in regret units);
2. the panel Spearman ρ between the base and the variant is at least the
   seed-replicate ρ minus 0.05.

If both hold for all four (geometry, family) pairs, the recommendation is to
drop jitter from the data-generation pipeline.

**Cross-evaluation groups.** Each jitter variant is cross-evaluated only
against its own base L1 mesh and its fellow variants. The un-jittered L1 is in
both groups.

## Running it

```bash
source /usr/lib/openfoam/openfoam2406/etc/bashrc
S=research/mesh_using_GNN/gamg_surrogate_test/scripts
python3 $S/prepare_refinement_study.py                 # meshes (system python: gmsh)
tmux new -s refinement                                   # not nohup, see ~/.claude/CLAUDE.md
.venv/bin/python $S/run_refinement_study.py --stage campaign
.venv/bin/python $S/run_refinement_study.py --stage cross
.venv/bin/python $S/analyse_refinement.py
```

`panel.json` is committed. Regenerating it with a different seed makes the
panel incomparable with earlier results.

## Known limitations

- There are two geometries, and both are steady `simpleFoam` RAS cases. The
  transient `buoyantPimpleFoam` thermalShell case is Test 1b, which needs a
  windowed cost definition.
- The unstructured and structured meshes differ in grading as well as cell
  type (see above), so a family effect is a *type + size-distribution* effect.
- 150 BO trials in a ~20-dimensional mixed space finds a good region, not
  necessarily the global optimum. The near-tie sets and the fixed panel are
  what make the comparisons robust to that.
- Timing is only meaningful on a quiet machine. The noise floor and drift
  re-runs measure how quiet it was, and the load average is logged per run.
