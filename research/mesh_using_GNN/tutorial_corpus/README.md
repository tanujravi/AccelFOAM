# Tutorial corpus: GAMG training data from the OpenFOAM v2406 tutorials

**Goal.** Build a training corpus for the GAMG network. The network's architecture is still open, so the corpus stores only what any architecture can use:
- one flat table of (case, GAMG config) → cost rows (`corpus.csv`);
- the prepared case itself (`data/<case_id>/`), from which mesh or matrix features can be computed later.

**First question (Step 3).** Does the application (solver) move the GAMG optimum on the same mesh? If it does, the corpus has to cover applications deliberately. If it doesn't, the budget goes to geometries (CLAUDE.md §12 data policy). The full corpus (Step 4) waits for this verdict.

## Pipeline

| step | script | runs a solver? | output |
|---|---|---|---|
| 0 inventory | `inventory.py` | no | `inventory.csv`: 532 tutorial cases, 249 candidates over 53 applications |
| 1 fvSolution | `fvsolution_norm.py`, `test_fvsolution_norm.py` | no (foamDictionary) | pressure block that `FullGamgConfig.write_to` can write |
| 2a prepare | `prepare.py` | mesh/pre-processing only | `data/<id>/`, `meta/<id>/prepare.json` |
| 2b smoke | `smoke.py` | **yes** | `meta/<id>/smoke.json`: criterion, symmetry, cost, projected campaign length |
| 3 application check | `pair_mesh.py`, `campaign.py`, `application_check.py`, `run_application_check.sh` | **yes** | `results/check_<A>__vs__<B>.json` |
| 4 corpus | `campaign.py --all-ready` | **yes** | `results/<id>.jsonl` |
| 5 export | `export.py` | no | `corpus.csv`, `cases.csv` |

The campaigns themselves are `../family_study/ax_batch.py` (Sobol 7 + BO 49, anchors, noise repeats, the 8-config panel, a reference run in every batch), unchanged except for two options added for this folder: `--procs-per-run` and `--smoothers`.

## Design (redo, 2026-10-05)

The first corpus run (2026-10-04/05) was deleted on request, so the data can be regenerated with a wider parameter set. The scale study's verdict (`../scale_study/README.md`) is the reason for the refined twins.

- **Search space v2** (`space_v2.py`, `ax_batch.py --space v2`):
  - smoother, nPre/nPost/nFinestSweeps, interpolateCorrection;
  - nCellsInCoarsestLevel 2–1000 on a log scale;
  - mergeLevels 1–3;
  - agglomerator faceAreaPair | algebraicPair;
  - processorAgglomerator none | masterCoarsest (parallel runs only).
- **Extra anchors** in every campaign: mergeLevels 2, algebraicPair, and masterCoarsest (parallel only). The panel is an 8-point Latin hypercube over v2.
- **One refined twin per case** (`<case_id>__ref<f>`), refinement chosen per case:
  - **blockMesh cases:** the divisions are scaled and the tutorial's own pre-processing reruns on the fine mesh. Factors 2, 1.5, 1.25 are tried, largest first.
  - **Other cases:** `refineMesh -all` (factor 2 only), then the initial fields are mapped from the unrefined copy with `mapFields`.
  - **Rejected and the next factor tried when:**
    - the estimated twin campaign exceeds 24 h;
    - the twin is over 150 MB;
    - refineMesh worsens mesh quality (new failed checks, or more than 10° extra non-orthogonality; the icoFoam/elbow triangle mesh goes from 36° to 72°);
    - the cell ratio is off by more than 30%;
    - the twin's default run fails or is too long.
  - **Not supported:** multi-region cases get no twin.
  - **Ranks:** the twin runs on 2 ranks (2D) or 3 ranks (3D), i.e. more processors for the finer mesh. The base runs as its tutorial does, capped at 3 ranks.
- **Cores: 10 in total.** Workers are CPUs 0–8 (serial: 9 runs per batch; 3 ranks: 3 per batch), and the driver is on CPU 9.
- **Unchanged:** one case at a time, smallest first; the shipped setup as an anchor; PCG tutorials switched to GAMG; the disk guard; no field data kept after a run.
- **The solver-check pairs** are ordinary cases in this run. There is no separate confirmation phase.

**Tested without running a solver:**
- both twin routes, mesh only: TJunction ×2 gives 3,875 → 31,000 cells; damBreak via refineMesh + mapFields keeps the water volume (alpha sum 324 → 1296 at 4× cells); the elbow twin is rejected by the quality gate;
- a full `ax_batch --space v2` campaign with a fake solver, serial and 3-rank;
- `test_gamg_config_field.py` and `test_fvsolution_norm.py`.

## What the 532 tutorial dirs are

| count | | |
|---|---|---|
| 249 | candidates | 161 ship GAMG, 77 PCG, 7 PBiCGStab, 4 smoothSolver; 14 multi-region |
| 86 | adjoint optimisation | out for now: optimisation loops, few distinct geometries |
| 68 | dynamic / moving mesh | out for now |
| 47 | not a flow solver (laplacianFoam, solids, mesh utilities, potentialFoam) | no pressure equation |
| 39 | no linear pressure solve (rhoCentralFoam, DSMC, molecular dynamics, scalarTransport) | no pressure equation |
| 16 | `setups.orig` templates | not cases |
| 13 | mesh built in another directory | |
| 7 | finiteArea / no application | |
| 3 | overset | |
| 3 | externalCoupled BCs (wait for an external program; would hang) | |
| 1 | multi-region without a fluid region | |

## What `prepare.py` changes compared with the shipped tutorial (all recorded in `prepare.json`)

- **Pre-processing:** the tutorial's own Allrun runs up to the first launch of the application. A shim named after the application stops it there. Cases without an Allrun get blockMesh.
- **Writing:** fields are written only at the end (`writeInterval` = run length). The cost is read from OpenFOAM's profiling in the last written time directory, so a final write is required. It also cuts disk I/O under concurrent runs. `adjustableRunTime` stays as it is; `timeStep`/`clockTime` writes become `runTime`.
- **fvSolution** (61 of 257 files over the 249 candidates, fluid regions included): regex keys are resolved into a literal `p` block, and a `pFinal` that is standalone, uses another solver (PCG in 14 multiphase cases), or sets its own solver entries becomes `{ $p; tolerance; relTol; [minIter; maxIter;] }`, so that a config reaches the final correctors too. Verified on all 257 against `foamDictionary -expand`: the effective `p` is unchanged, and `pFinal` changes only in the reported `final_overrides`. The untouched file is kept as `fvSolution.shipped`.
- **Shipped-setup anchor:** every campaign runs the tutorial's own `fvSolution.shipped` once (`shipped_config.py`, phase `shipped`, not a GP point). This records GAMG vs the shipped PCG, and the effect of shipped GAMG entries (`agglomerator`, `mergeLevels`, ...) that the reference run drops.

## Caveats to keep in view

- **The reference run is not exactly the tutorial's block.** `write_to` replaces the whole pressure block, so tutorial-specific entries (`agglomerator`, `mergeLevels`, `nCellsInCoarsestLevel 1`, ...) fall back to stock values. For PCG tutorials the reference is stock GAMG with GaussSeidel. The shipped-setup anchor covers the gap.
- **Multi-region cost** is the sum of `fvMatrix::solve.<region>::p_rgh` over the fluid regions, with one config shared by all of them.
- **Concurrency changes rankings** ([family_study](../family_study/README.md)). The campaign optimum is a candidate. Cross-case verdicts come from the confirmation runs, at 2 at a time.
- **CPU topology.** This machine is an i7-12700H: logical CPUs 0–11 are 6 P-cores × 2 hyperthreads, and 12–19 are E-cores (3.5 vs 4.6 GHz). The worker set should be one core type; the default is 0–11, with the driver on 12.
- `periodicHill/steadyState` decomposes into 16 and `incompressible/simpleFoam/motorBike` has no decomposeParDict of its own. Both need a decision before Step 4.

## Unstructured variants (added 2026-10-05; refined twins postponed)

Every case also gets `<case_id>__unstruct` (`unstruct.py`). It has the same domain, patches, BCs and physics, re-meshed with triangles/tetrahedra plus 3 prism layers on the walls:
- **Size:** the cell count is matched to the structured base within 15%.
- **Layers:** the first layer is the base's median wall-cell height, growth 1.2.
- **2D:** gmsh triangles with a quad wall layer, extruded one cell.
- **3D:** gmsh tets from the re-parametrised boundary, plus snappyHexMesh layer-only prisms.
- **Fields** are mapped from the base with `mapFields`, patch by name. Zones a solver dictionary refers to are rebuilt with topoSet.

**Out of scope:** multi-region; cyclic/AMI/wedge/mapped patches; used zones without a topoSetDict.

**Robust settings:** if the default run diverges with the tutorial's (structured-mesh) settings, the variant gets at least 1, then 2 non-orthogonal correctors and `limited corrected 0.5`, then `0.33`, in both `fvSolution` and `fvSolution.shipped`. The level is recorded in `prepare.json` (`unstruct.robust`).

**Test cases (2026-10-05):**

| case | structured cells | unstructured cells | unstructured mesh | smoke |
|---|---|---|---|---|
| simpleFoam/pitzDaily | 12,225 | 13,022 (12,019 prisms + 1,003 layer hexes) | OK, non-orth 69° | runs as shipped; DIC 0.75 struct vs 0.97 unstruct |
| interFoam/damBreak | 2,268 | 2,415 (2,171 prisms + 244 layer hexes; layer capped by the 24 mm obstacle) | OK, 72° | runs; shipped PCG 0.46 struct / 0.66 unstruct |
| simpleFoam/squareBend | 112,000 | 116,028 (71k tets + 45k prisms, 3 layers on 99.95% of wall faces) | OK, 76° | diverges as shipped and at level 1; level 2 runs the default, but DIC/FDIC/symGS fail (stability edge, as in the refinement study) |

## Status

- **2026-10-05:** set up and tested on the 3 cases above; **the corpus run is not started.** It waits for Tanuj's go-ahead.
- The driver runs base + unstructured per case; refined twins are off (`ENABLE_TWINS = False`).

## Running, pausing, resuming

- **Driver:** `run_corpus.py`, run as the systemd user unit `accelfoam-corpus`. It processes one case at a time (prepare, then smoke, then campaign), smallest first. It skips everything already done, so starting it again resumes.
- **Pause:** `bash pause_corpus.sh` (with `DELAY=0` for "now") stops the driver after the next finished campaign and clears `/tmp` run directories. Campaigns resume from `results/<case>.jsonl`.
- **Resume:**
  ```
  cd research/mesh_using_GNN/tutorial_corpus
  systemd-run --user --unit=accelfoam-corpus --working-directory=$PWD bash -c \
    'source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1; exec ../../../.venv/bin/python run_corpus.py'
  ```
- **Logs:**
  - `results/corpus.log`
  - `results/corpus_status.json` (per case)
  - `results/check_*.json` (solver-check verdicts)
