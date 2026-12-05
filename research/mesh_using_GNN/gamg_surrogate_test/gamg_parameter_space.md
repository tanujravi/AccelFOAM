# GAMG parameter space (OpenFOAM v2406, from source)

Extracted directly from source this session — see the plan file for the grep
commands used. Purpose: choose the fixed config menu (Step 1) from the full
space, not from memory or documentation that may be stale for this exact
build.

Sources:
- `src/OpenFOAM/matrices/lduMatrix/solvers/GAMG/GAMGSolver.C` (lines 361-379,
  reads; constructor init list for defaults)
- `src/OpenFOAM/matrices/lduMatrix/solvers/GAMG/GAMGAgglomerations/GAMGAgglomeration/GAMGAgglomeration.C` (line 252, 322)
- `src/OpenFOAM/matrices/lduMatrix/solvers/GAMG/GAMGAgglomerations/pairGAMGAgglomeration/pairGAMGAgglomeration.C` (line 49)
- `src/OpenFOAM/matrices/lduMatrix/smoothers/` (directory listing)

## Solver controls (`GAMGSolver.C:361-379`)

| parameter | default | impact (subjective, for menu prioritization) |
|---|---|---|
| `nPreSweeps` | `0` | med |
| `preSweepsLevelMultiplier` | `1` | low |
| `maxPreSweeps` | `4` | low |
| `nPostSweeps` | `2` | **high** |
| `postSweepsLevelMultiplier` | `1` | low |
| `maxPostSweeps` | `4` | low |
| `nFinestSweeps` | `2` | med |
| `cacheAgglomeration` | `true` | **high on steady runs** |
| `interpolateCorrection` | `false` | med |
| `scaleCorrection` | `matrix.symmetric()` | med — **default depends on the matrix**, not a fixed constant |
| `directSolveCoarsest` | `false` | low |

## Agglomeration (`GAMGAgglomeration.C:252,322`; `pairGAMGAgglomeration.C:49`)

| parameter | default | impact |
|---|---|---|
| `nCellsInCoarsestLevel` | `10` | **high** — the classic tuning knob |
| `agglomerator` | `faceAreaPair` | med |
| `mergeLevels` | `1` | med |

**Agglomerators actually built in this installation:** `faceAreaPair`,
`algebraicPair`, `dummy` (+ `pairGAMG` base class). **`MGridGen` is NOT
built here** — do not put it in the menu, it will fail to run.

## Smoother (`smoother` dictionary entry)

Available (from `src/OpenFOAM/matrices/lduMatrix/smoothers/`):

- `GaussSeidel` — sym + asym
- `symGaussSeidel` — sym + asym
- `nonBlockingGaussSeidel` — sym + asym
- `DIC` — **symmetric only**
- `DICGaussSeidel` — **symmetric only**
- `FDIC` — **symmetric only**
- `DILU` — sym + asym
- `DILUGaussSeidel` — sym + asym

Since the incompressible pEqn is symmetric (verified: `fvm::laplacian` with
no convective/asymmetric term), `DILU`/`DILUGaussSeidel` are the asymmetric
counterparts of `DIC`/`DICGaussSeidel` and are **near-duplicates for this
matrix** — don't spend menu slots on both members of a pair.

## Other relevant controls (not GAMG-specific, but part of the solver dict)

- `tolerance`, `relTol`, `minIter`, `maxIter` — generic `lduMatrix::solver`
  controls, apply to GAMG too.
- `coarsestLevelCorr` sub-dictionary (`GAMGSolver.C:282`) — controls the
  coarsest-level direct/iterative solve.

## Menu construction guidance (for Step 1)

Prioritize the **high-impact** rows: `nCellsInCoarsestLevel`, `nPostSweeps`,
`smoother`, `agglomerator`, `mergeLevels`, `cacheAgglomeration`. Keep the
menu small (~12-20 configs) and **version it explicitly** — it must be
byte-identical between label generation (Step 3) and evaluation (Step 4), or
the labels and the classifier's output indices silently disagree.
