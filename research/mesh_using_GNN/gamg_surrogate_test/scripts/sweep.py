"""
sweep.py

Runs a set of GAMG configs across a set of cases, in parallel, writing one
JSON-lines record per (case, config) pair.

Used for both the scale-invariance reconnaissance and, later, the full
cost campaign. Output is append-only JSONL so a partial/interrupted sweep
is still usable and can be resumed.

Parallelism: each solver process is single-threaded (no -parallel anywhere),
so N workers use N cores. Workers are pinned to disjoint single cores via
taskset so they neither oversubscribe nor migrate, which also keeps timings
as clean as a shared machine allows.

TIMING CAVEAT: for wall-clock to be meaningful the machine must be
otherwise idle AND n_workers must leave headroom. Iteration counts are
exact regardless -- prefer them while the machine is shared.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from gamg_config import GamgConfig
from run_case import run_case


def _one(args: tuple) -> dict:
    case, cfg_kwargs, core, work_root, timeout_s = args
    cfg = GamgConfig(**cfg_kwargs)
    work = Path(work_root) / f"{Path(case).name}__{cfg.label()}"
    r = run_case(case, work, cfg, cores=str(core), timeout_s=timeout_s)
    d = dict(r.__dict__)
    d["case_name"] = Path(case).name
    return d


def sweep(
    cases: list[str],
    configs: list[GamgConfig],
    out_path: str | Path,
    cores: list[int],
    work_root: str | Path = "/tmp/accelfoam_sweep",
    timeout_s: int = 1800,
) -> list[dict]:
    """Run every (case, config) pair; append each result to out_path."""
    tasks = []
    for i, case in enumerate(cases):
        for j, cfg in enumerate(configs):
            core = cores[(i * len(configs) + j) % len(cores)]
            tasks.append((case, cfg.as_dict(), core, str(work_root), timeout_s))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=len(cores)) as ex, \
            open(out_path, "a") as fh:
        futs = {ex.submit(_one, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                d = fut.result()
            except Exception as e:  # noqa: BLE001
                case, cfg_kwargs, *_ = futs[fut]
                d = {
                    "case": case, "case_name": Path(case).name,
                    "config": cfg_kwargs, "ok": False,
                    "error": f"worker raised: {e}",
                }
            results.append(d)
            fh.write(json.dumps(d) + "\n")
            fh.flush()
            done += 1
            status = "ok" if d.get("ok") else f"FAIL({d.get('error') or d.get('returncode')})"
            print(f"[{done}/{len(tasks)}] {d.get('case_name')} "
                  f"{d.get('config_label','?')[:45]:45s} "
                  f"p_iters={d.get('p_iterations_total')} {status}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cores", default="0,1,2,3,4,5")
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    # placeholder: callers normally import sweep() with an explicit config list
    from gamg_config import DEFAULT_CONFIG
    sweep(args.cases, [DEFAULT_CONFIG], args.out,
          [int(c) for c in args.cores.split(",")], timeout_s=args.timeout)


if __name__ == "__main__":
    main()
