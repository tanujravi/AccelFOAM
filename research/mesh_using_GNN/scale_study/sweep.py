#!/usr/bin/env python3
"""
sweep.py

Scale study, step 3: the targeted sweep at one (mesh, ranks) point.

Grid, everything else at stock GAMG (GaussSeidel, pre 0 / post 2 / finest 2,
no interpolateCorrection, the tutorial's tolerances):
    nCellsInCoarsestLevel  2, 10, 50, 250, 1000
    mergeLevels            1 (default), 2
    processorAgglomerator  none (default), masterCoarsest, eager   [parallel only]

The measurement is ../gamg_surrogate_test/scripts/confirm.py: each repeat
starts with the stock reference and then runs the grid in a seeded shuffle,
one run at a time; rows go to results/<point>.jsonl (phase "confirm") and a
finished (config, repeat) pair is skipped on resume. Ranks sit on distinct
physical P-cores (CPU 2k is core k; 2k+1 is its hyperthread).

CLI (RUNS THE SOLVER):
    python sweep.py M_np2 [--reps 2] [--smoke]
--smoke runs every processorAgglomerator / mergeLevels variant once at c10
and prints what the log says, instead of the sweep.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from confirm import confirm  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402
from run_case import run_case  # noqa: E402

C_GRID = [2, 10, 50, 250, 1000]
ML_GRID = [None, 2]                       # None = OpenFOAM default 1
PA_GRID = [None, "masterCoarsest", "eager"]
CORES = {1: "0", 2: "0,2", 6: "0,2,4,6,8,10"}
REFERENCE = FullGamgConfig()              # stock GAMG: c10, mergeLevels 1, no proc agglomeration


def grid(n_procs: int) -> list[FullGamgConfig]:
    pas = PA_GRID if n_procs > 1 else [None]
    return [FullGamgConfig(nCellsInCoarsestLevel=c, mergeLevels=ml, processorAgglomerator=pa)
            for pa in pas for ml in ML_GRID for c in C_GRID]


def smoke(point: str, info: dict) -> None:
    n = info["n_procs"]
    for cfg in [REFERENCE, FullGamgConfig(mergeLevels=2)] + (
            [FullGamgConfig(processorAgglomerator=p) for p in PA_GRID[1:]] if n > 1 else []):
        work = Path(f"/tmp/accelfoam_scale_smoke_{point}")
        try:
            r = run_case(HERE / "data" / point, work, cfg, cores=CORES[n], timeout_s=1800,
                         solver="simpleFoam", field="p", criterion="endTime", n_procs=n,
                         keep_case=True)
            log = (work / "log.simpleFoam").read_text(errors="ignore")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        fatal = "FOAM FATAL" in log
        print(json.dumps({"label": cfg.label()[-60:], "ok": r.ok, "converged": r.converged,
                          "steps": r.simple_iterations, "p_iter": r.p_iterations_total,
                          "p_solve": r.p_solve_time, "error": r.error, "fatal": fatal}),
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    info = json.loads((HERE / "data" / "cases.json").read_text())[a.point]
    if a.smoke:
        smoke(a.point, info)
        return
    (HERE / "results").mkdir(exist_ok=True)
    n = info["n_procs"]
    cands = [c.as_dict() for c in grid(n)]
    confirm(a.point, cands, CORES[n], a.reps, 1800, HERE, REFERENCE,
            {"solver": "simpleFoam", "field": "p", "criterion": "endTime", "n_procs": n})


if __name__ == "__main__":
    main()
