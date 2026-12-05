#!/usr/bin/env python3
"""
smoke.py -- step 3 of README.md: does a serial 0-1 s run work, and what
does it cost?

Runs on ONE case, one after another on one core:
    shipped config (FDIC) x2   -> repeat noise, step-count determinism
    stock GaussSeidel     x1   -> a second config through the same path
The first run's case directory is kept for inspection.

Rows go to results/smoke_<case>.jsonl.

CLI
---
    python smoke.py nominal_r05 --cores 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from gamg_config_full import FullGamgConfig, read_back  # noqa: E402
from run_case import run_case  # noqa: E402

RUN_KW = {"solver": "buoyantPimpleFoam", "field": "p_rgh", "criterion": "endTime"}
PLAN = [("shipped", FullGamgConfig(smoother="FDIC")),
        ("shipped", FullGamgConfig(smoother="FDIC")),
        ("stock", FullGamgConfig())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--cores", default="0")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()

    case = HERE / "data" / a.case
    out = HERE / "results" / f"smoke_{a.case}.jsonl"
    out.parent.mkdir(exist_ok=True)
    work = HERE / "work" / f"smoke_{a.case}"
    rows = []
    for i, (name, cfg) in enumerate(PLAN):
        r = run_case(case, work / f"{i}_{name}", cfg, cores=a.cores,
                     timeout_s=a.timeout, keep_case=(i == 0), **RUN_KW)
        d = dict(r.__dict__, case_name=a.case, phase="smoke", trial_number=i)
        if i == 0:
            d["read_back"] = read_back(work / f"{i}_{name}", field="p_rgh")
        with open(out, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        rows.append(d)
        share = (r.p_solve_time / r.execution_time) if r.p_solve_time and r.execution_time else None
        print(f"{i} {name:8s} ok={r.ok} end={r.converged} steps={r.simple_iterations} "
              f"p_rgh_its={r.p_iterations_total} p_rgh_s={r.p_solve_time} "
              f"exec_s={r.execution_time} wall_s={r.wall_time:.0f} "
              f"p_share={share and round(share, 3)} err={r.error}", flush=True)

    s = [d["simple_iterations"] for d in rows]
    print(f"\nstep counts {s}  (spread {max(s) - min(s)})")
    t = [d["p_solve_time"] for d in rows[:2]]
    if all(t):
        print(f"shipped repeat p_rgh time {t}  diff {abs(t[0] - t[1]) / min(t):.1%}")
        print(f"stock / shipped p_rgh time {rows[2]['p_solve_time'] / (sum(t) / 2):.3f}")


if __name__ == "__main__":
    main()
