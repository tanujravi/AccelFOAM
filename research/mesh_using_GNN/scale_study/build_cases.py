#!/usr/bin/env python3
"""
build_cases.py

Scale study, step 2: the squareBend mesh ladder and its decompositions.

    data/<level>_np1/   serial case (also the source for the decomposed ones)
    data/<level>_np<N>/ the same case decomposed with scotch into N ranks
    data/cases.json     cell counts, ranks, cells per rank, block divisions

Levels scale blockMesh's division counts per direction (refine_mesh.py), so
geometry, BCs and physics are unchanged: S 0.5 (~14k), M 1 (112k, shipped),
L 1.5 (~380k). Pre-processing is the tutorial's own Allrun up to the solver
(../tutorial_corpus/prepare.py: blockMesh + topoSet); the run length stays
the shipped 500 SIMPLE iterations; fields are written only at the end.

CLI (needs the OpenFOAM environment; mesh utilities only, no solver):
    python build_cases.py [--levels S M L]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))
sys.path.insert(0, str(HERE.parent / "tutorial_corpus"))

from fvsolution_norm import normalize  # noqa: E402
from prepare import TUT, decompose, n_cells, run_preprocessing, set_final_write_only  # noqa: E402
from refine_mesh import refine_blockmeshdict  # noqa: E402

TUTORIAL = "incompressible/simpleFoam/squareBend"
LEVELS = {"S": 0.5, "M": 1.0, "L": 1.5}
RANKS = {"S": [1], "M": [1, 2, 6], "L": [1, 2, 6]}


def build_level(level: str, factor: float) -> list[dict]:
    data = HERE / "data"
    base = data / f"{level}_np1"
    logdir = HERE / "logs" / f"build_{level}"
    shutil.rmtree(base, ignore_errors=True)
    shutil.rmtree(logdir, ignore_errors=True)
    logdir.mkdir(parents=True)
    shutil.copytree(TUT / TUTORIAL, base)
    bm = base / "system" / "blockMeshDict"
    stats = refine_blockmeshdict(bm, bm, factor) if factor != 1.0 else {"divisions": None}
    pre = run_preprocessing(base, "simpleFoam", "0-11", logdir)
    if not pre["solver_reached"]:
        raise RuntimeError(f"{level}: pre-processing did not reach the solver, see {logdir}")
    if not (base / "0").exists():
        shutil.copytree(base / "0.orig", base / "0")
    normalize(base, "p")
    write = set_final_write_only(base)
    nc = n_cells(base)
    out = []
    for n in RANKS[level]:
        case = base if n == 1 else data / f"{level}_np{n}"
        if n > 1:
            shutil.rmtree(case, ignore_errors=True)
            shutil.copytree(base, case)
            decompose(case, n, logdir)
        out.append({"point": case.name, "level": level, "factor": factor, "n_cells": nc,
                    "n_procs": n, "cells_per_rank": nc / n,
                    "decomposition": "scotch" if n > 1 else None,
                    "divisions": stats["divisions"], "write": write})
        print(json.dumps({k: out[-1][k] for k in ("point", "n_cells", "n_procs", "cells_per_rank")}),
              flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", nargs="+", default=list(LEVELS))
    a = ap.parse_args()
    (HERE / "data").mkdir(exist_ok=True)
    reg = HERE / "data" / "cases.json"
    cases = json.loads(reg.read_text()) if reg.exists() else {}
    for lv in a.levels:
        for c in build_level(lv, LEVELS[lv]):
            cases[c["point"]] = c
    reg.write_text(json.dumps(cases, indent=1))


if __name__ == "__main__":
    main()
