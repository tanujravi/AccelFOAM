#!/usr/bin/env python3
"""
smoke.py -- one shipped-default run per BC variant, before any campaign.

Checks, per variant:
  - steady:    converges to residualControl within endTime (5000 iterations)
  - transient: reaches endTime without divergence (osc15 reverses the inlet)
  - cost:      p-solve time and wall time, to size the campaigns
Runs up to --parallel variants at a time, one core each.

Rows go to results/smoke.jsonl.

CLI
---
    python smoke.py --cores 0-5
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))
sys.path.insert(0, str(HERE.parent / "family_study"))

from ax_batch import parse_cores  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402
from run_case import run_case  # noqa: E402


def run_kw(variant: str) -> dict:
    """Solver settings per variant kind; also used by run_campaigns.sh."""
    if variant.startswith("steady"):
        return {"solver": "simpleFoam", "field": "p", "criterion": "residualControl",
                "default_smoother": "GaussSeidel"}
    return {"solver": "pimpleFoam", "field": "p", "criterion": "endTime",
            "default_smoother": "DICGaussSeidel"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cores", required=True)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--variants", nargs="*", default=None)
    a = ap.parse_args()
    cores = parse_cores(a.cores)
    variants = a.variants or sorted(p.name for p in (HERE / "data").iterdir() if p.is_dir())
    out = HERE / "results" / "smoke.jsonl"
    out.parent.mkdir(exist_ok=True)

    def one(i_v):
        i, v = i_v
        kw = run_kw(v)
        cfg = FullGamgConfig(smoother=kw.pop("default_smoother"))
        r = run_case(HERE / "data" / v, HERE / "work" / f"smoke_{v}", cfg,
                     cores=cores[i % len(cores)], timeout_s=a.timeout, **kw)
        return v, r

    with ThreadPoolExecutor(max_workers=len(cores)) as ex:
        for v, r in ex.map(one, enumerate(variants)):
            d = dict(r.__dict__, case_name=v, phase="smoke", trial_number=0,
                     n_concurrent=min(len(cores), len(variants)))
            with open(out, "a") as fh:
                fh.write(json.dumps(d) + "\n")
            print(f"{v:18s} ok={r.ok} done={r.converged} steps={r.simple_iterations} "
                  f"p_its={r.p_iterations_total} p_s={r.p_solve_time} wall_s={r.wall_time:.0f} "
                  f"err={r.error}", flush=True)


if __name__ == "__main__":
    main()
