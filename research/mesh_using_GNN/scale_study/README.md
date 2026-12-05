# Scale study: does refinement (and rank count) move the scale-dependent GAMG settings?

**Question (2026-10-05).** If a simple case is refined hard, with more ranks for the finer mesh, do the optimal `nCellsInCoarsestLevel`, `mergeLevels` and `processorAgglomerator` move? The answer decides whether the regenerated BO corpus needs refined twins of each tutorial.

**Verdict, accepted by Tanuj:** the best region is stable, but where a bad choice starts to hurt moves with mesh size and rank count. **Decision: every corpus tutorial also gets one refined twin.**

## Setup

- **Case:** `incompressible/simpleFoam/squareBend` (3D hexahedral mesh, 500 SIMPLE iterations as shipped). Run as the stock GAMG config (GaussSeidel, pre 0 / post 2 / finest 2), with only the swept settings changed.
- **Mesh levels:** blockMesh divisions scaled (`build_cases.py`): S 14k, M 112k, L 378k cells. Decomposition: scotch.
- **Grid** (`sweep.py`):
  - nCellsInCoarsestLevel {2, 10, 50, 250, 1000}
  - mergeLevels {1, 2}
  - processorAgglomerator {none, masterCoarsest, eager}, parallel points only
- **Repeats:** 2, in shuffled order. Each repeat block starts with a stock reference run, using `../gamg_surrogate_test/scripts/confirm.py`.
- **Measurement:** one run at a time, ranks on distinct physical P-cores (CPUs 0,2,4,...). Cost = p-solve time, max over ranks.
- **Hardware limit:** a single node, ≤6 ranks, shared-memory MPI. Multi-node behaviour (where processorAgglomerator is meant to pay off) is untested.

**Completed points:**
- S_np1, M_np1, M_np2, M_np6: complete.
- L_np6: second repeat about 80% complete.
- L_np2, L_np1: not run (stopped by request once the answer was clear).

## Results

Full tables: `results/tables.md` (`python analyse.py`). The repeat spread is 1–2%, except M_np6 (~8%: 19k cells per rank, 2.4 s of pressure solve).

**mergeLevels 2, processorAgglomerator none** (cost relative to stock c10 / mergeLevels 1):

| point | cells per rank | c2 | c10 | c50 | c250 | c1000 |
|---|---|---|---|---|---|---|
| S_np1 | 14k | 0.75 | 0.73 | 0.71 | 0.97 | 1.30 |
| M_np1 | 112k | 0.79 | 0.73 | 0.74 | 0.74 | 0.82 |
| M_np2 | 56k | 0.74 | 0.74 | 0.73 | 0.79 | 1.05 |
| M_np6 | 19k | 0.78 | 0.79 | 0.82 | 0.96 | 1.61 |
| L_np6 | 63k | 0.81 | 0.82 | 0.82 | 0.92 | 1.33 |

1. **nCellsInCoarsestLevel.**
   - The best value stays small (2–50) at every point, within noise.
   - The upper edge of the safe range moves:
     - it rises with refinement in serial (c250 hurts at 14k, is harmless at 112k);
     - it falls with rank count at a fixed mesh (112k: c250 at 0.74, 0.79, 0.96 for 1, 2, 6 ranks);
     - it falls with rank count at similar cells per rank (56k vs 63k: 0.79 at 2 ranks vs 0.92 at 6).
   - This fits the source: coarsening stops at `nProcs × nCellsInCoarsestLevel` total cells (GAMGAgglomeration.C:225).
   - So the model needs both cell count and rank count.
2. **mergeLevels 2 is the largest lever** at every point (−19% to −29%). Its gain shrinks as the problem grows: 0.71 at 14k serial, 0.81 at 378k with 6 ranks. Stock GAMG uses 1.
3. **processorAgglomerator** (≤6 ranks, one node):
   - eager is always worse: 1.2–1.7× with mergeLevels 1.
   - masterCoarsest ties with none at small c, but blows up at large c (c1000 at 6 ranks: 3–4.5×, and one config failed).
   - Any benefit at high rank counts can't be tested here.
4. **Failures are data.** c1000 with mergeLevels 1 on the 14k mesh crashes deterministically (SIGFPE at iteration 18, both repeats).

## Consequences for the corpus regeneration

- **One refined twin per tutorial.**
- **Varying the rank count** is a cheap extra axis (same mesh, other decompositions). Rank count is a model input.
- **Search space:**
  - smoother, nPre/nPost/nFinestSweeps, interpolateCorrection;
  - nCellsInCoarsestLevel (log, 2–1000);
  - mergeLevels {1, 2} (maybe 3);
  - agglomerator {faceAreaPair, algebraicPair};
  - processorAgglomerator {none, masterCoarsest} on parallel runs. Drop eager, which is never better here.

## Files

- `build_cases.py`: the mesh ladder and decompositions
- `sweep.py`: the grid at one point, plus `--smoke`
- `run_study.sh`: all points as a systemd unit
- `analyse.py`: the tables and summary
- `results/<point>.jsonl`: the raw runs
- `data/`: the 7 prepared cases (~290 MB). Delete them if disk is needed.
