"""
cross_eval.py

Stage 2 of the refinement study: run every mesh's best configs on every
OTHER mesh of the same geometry, so transfer regret can be measured directly:

    regret(i -> j) = cost_j(best config found on i) - cost_j(best on j)
                     -------------------------------------------------
                          cost_j(default) - cost_j(best on j)

i.e. the fraction of mesh j's available speedup that is lost by tuning on
mesh i instead. Both families are included, so this also answers "does a
config tuned on a structured mesh transfer to the unstructured one".

For one target mesh, this reads the stage-1 results of all meshes in its
geometry, takes each mesh's top-K configs (ok AND converged, lowest
relative cost, any phase), and runs the ones not already measured on the
target. The default is re-run at the start and the end, so the rows can be
normalized against a same-session denominator.

Appends rows (phase "cross", plus "cross_default") to the target's own
results file, so the analysis sees one file per mesh.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from gamg_config_full import DEFAULT_FULL_CONFIG, FullGamgConfig
from run_case import run_case


def load_rows(path: Path) -> list[dict]:
    """Rows of one mesh's results file, CLEAN rows only (pre-restart rows of
    the first night are dropped -- see remeasure.py)."""
    if not path.exists():
        return []
    from remeasure import restart_boundary
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows[restart_boundary(path.stem):]


def default_cost(rows: list[dict], metric: str) -> float | None:
    vals = sorted(r[metric] for r in rows
                  if r["config_label"] == DEFAULT_FULL_CONFIG.label()
                  and r["ok"] and r["converged"] and r.get(metric))
    return vals[len(vals) // 2] if vals else None


def top_configs(rows: list[dict], k: int, metric: str) -> list[dict]:
    good = [r for r in rows if r["ok"] and r["converged"] and r.get(metric)]
    best: dict[str, float] = {}
    cfg_of: dict[str, dict] = {}
    for r in good:
        lab = r["config_label"]
        if lab not in best or r[metric] < best[lab]:
            best[lab], cfg_of[lab] = r[metric], r["config"]
    return [cfg_of[lab] for lab in sorted(best, key=best.get)[:k]]


def cross_evaluate(target: Path, siblings: list[Path], results_dir: Path,
                   k: int, metric: str, cores: str | None, timeout_s: int) -> None:
    out = results_dir / f"{target.name}.jsonl"
    measured = {r["config_label"] for r in load_rows(out)}

    wanted: dict[str, dict] = {}
    for sib in siblings:
        for cfg in top_configs(load_rows(results_dir / f"{sib.name}.jsonl"), k, metric):
            wanted.setdefault(FullGamgConfig(**cfg).label(), cfg)
    todo = [c for lab, c in wanted.items() if lab not in measured]
    print(f"[{target.name}] {len(wanted)} top configs from {len(siblings)} meshes, "
          f"{len(todo)} not yet measured here", flush=True)

    work = Path(f"/tmp/accelfoam_cross_{target.name}_{os.getpid()}")
    with open(out, "a") as fh:
        def record(r, phase, i):
            d = dict(r.__dict__)
            d.update(case_name=target.name, phase=phase, trial_number=i)
            fh.write(json.dumps(d) + "\n")
            fh.flush()

        record(run_case(target, work / "d0", DEFAULT_FULL_CONFIG, cores=cores,
                        timeout_s=timeout_s), "cross_default", 0)
        for i, cfg in enumerate(todo):
            r = run_case(target, work / f"c{i}", FullGamgConfig(**cfg),
                         cores=cores, timeout_s=timeout_s)
            record(r, "cross", i)
            print(f"  cross {i}: {r.config_label[:60]} {getattr(r, metric)} "
                  f"converged={r.converged}", flush=True)
        record(run_case(target, work / "d1", DEFAULT_FULL_CONFIG, cores=cores,
                        timeout_s=timeout_s), "cross_default", 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target")
    ap.add_argument("--siblings", nargs="+", required=True,
                    help="all meshes of the target's geometry (target may be included)")
    ap.add_argument("--results", required=True)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--metric", default="p_solve_time")
    ap.add_argument("--cores", default=None)
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()
    target = Path(args.target)
    siblings = [Path(s) for s in args.siblings if Path(s).name != target.name]
    cross_evaluate(target, siblings, Path(args.results), args.top_k, args.metric,
                   args.cores, args.timeout)


if __name__ == "__main__":
    main()
