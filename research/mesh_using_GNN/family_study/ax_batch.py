#!/usr/bin/env python3
"""
ax_batch.py

Batched version of ../gamg_surrogate_test/scripts/ax_campaign.py: the same
Ax optimisation (search space, anchors, failure score, objective), but
K configurations are evaluated at a time, each serially on its own core.

Why a separate driver rather than a flag on ax_campaign.py: the refinement
study's campaigns and their resume logic run through ax_campaign.py
unchanged, and batching changes the run order that resume depends on.

Batch layout
------------
Every batch = 1 reference run + up to K-1 others, started together on K
cores. The reference is the shipped default EXPRESSED IN THE SEARCH SPACE
(to_config(default_trial): FDIC c10, but with the space's fixed
maxPre/PostSweeps 10), so it is also a GP observation and all K runs of a
batch inform the GP. It is the drift/load reference: rows carry `batch`,
so analysis can normalise each run by the reference measured under the
same concurrent load. The shipped config itself (stock caps 4) is measured
by the anchor and noise runs, which tie the two together. (With K concurrent jobs
the per-run time is higher than on an idle machine; what is compared is
always runs from the same conditions.)

Order:
  1. anchors (anchors_for(shipped)), noise repeats of the default,
     the Ax default trial and the common panel -- all known in advance
  2. Ax: Sobol n_sobol, then BO_MIXED n_bo, asked K-1 at a time
     (get_next_trials; BoTorch accounts for pending points)

The objective handed to Ax is the raw p-solve time (as in ax_campaign.py);
failures score BAD_MULTIPLE x the median default.

Every run whose config IS a point of the search space is a GP
observation, not only the Ax-generated ones (repeats become replicate
observations, which also inform the GP's noise level). Runs of configs
outside the space are recorded but NOT given to the GP: the shipped
default and the anchors keep stock maxPre/PostSweeps 4, while the space
fixes 10, and with the level multiplier at 1 the coarse levels then get
different sweep counts (measured on nominal: 130,151 vs 125,683 p_rgh
iterations for "the same" FDIC c10). Labelling those runs with in-space
parameters would feed the GP the wrong point -- the first nominal campaign
did exactly that (fixed 2026-10-03, see README). Batches are synchronous:
all results of a batch are in the GP before the next batch is generated.

Resume: rows already in --out are reused. Phases are keyed by
(phase, trial_number), Ax trials are re-attached with their mean value.

CLI
---
    taskset -c 8 python ax_batch.py data/nominal_r05 --out results/nominal_r05.jsonl \\
        --cores 0-7 --panel panel_ax.json

Parallel runs and restricted smoothers (added for ../tutorial_corpus/):
  --procs-per-run N   each run is `mpirun -np N` on N consecutive cores of
                      --cores (the case must already be decomposed into N),
                      so a batch holds len(cores) // N runs.
  --smoothers a,b,..  the smoother choices of the search space, e.g. without
                      the symmetric-only DIC/FDIC/DICGaussSeidel for an
                      asymmetric pressure matrix. Anchors and panel points
                      with other smoothers are skipped. The shipped default
                      smoother is always kept in the space, so the
                      in-space default trial stays valid.
  --regions a,b       multi-region case: the config goes into every listed
                      region's fvSolution; cost = sum over the regions.
  --shipped S,SM      add one anchor run of the tutorial's own fvSolution
                      (pressure solver S, smoother SM or "none"), see
                      ../tutorial_corpus/shipped_config.py. Not a GP point.
  --space v2          the widened space of ../tutorial_corpus/space_v2.py
                      (+ mergeLevels, agglomerator, processorAgglomerator on
                      parallel runs); its own default trial, extra anchors
                      and an auto-generated panel (--panel is ignored).
All default to the old behaviour (serial, all six smoothers, no extras).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gamg_surrogate_test" / "scripts"))

from ax_campaign import (BAD_MULTIPLE, DEFAULT_TRIAL, SEARCH_SPACE,  # noqa: E402
                         anchors_for, to_config)
import copy  # noqa: E402
from gamg_config_full import FullGamgConfig  # noqa: E402
from run_case import run_case  # noqa: E402

AX_PHASES = ("ax_default", "panel", "ax_sobol", "ax_bo")


def in_space(r: dict) -> bool:
    # NB: `to_config` is rebound in main() for --space v2
    """True if the run's config is exactly the search-space point its
    ax_params name (see the module docstring for why this matters)."""
    return bool(r.get("ax_params")) and to_config(r["ax_params"]).as_dict() == r["config"]


def params_of(cfg: FullGamgConfig) -> dict:
    """The search-space coordinates of a FullGamgConfig, recorded on every
    row for analysis. NOT the same config when cfg's other fields (e.g.
    maxPostSweeps) differ from to_config()'s fixed ones -- in_space() tells."""
    return {"nPreSweeps": cfg.nPreSweeps, "nPostSweeps": cfg.nPostSweeps,
            "nFinestSweeps": cfg.nFinestSweeps,
            "nCellsInCoarsestLevel": cfg.nCellsInCoarsestLevel,
            "smoother": cfg.smoother,
            "interpolateCorrection": "yes" if cfg.interpolateCorrection else "no"}


def parse_cores(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += [str(i) for i in range(int(a), int(b) + 1)]
        else:
            out.append(part)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cores", required=True, help="worker cores, one run per core, e.g. 0-7")
    ap.add_argument("--panel", default=None)
    ap.add_argument("--sobol", type=int, default=10)
    ap.add_argument("--bo", type=int, default=50)
    ap.add_argument("--noise", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--solver", default="buoyantPimpleFoam")
    ap.add_argument("--field", default="p_rgh")
    ap.add_argument("--criterion", default="endTime", choices=["residualControl", "endTime"])
    ap.add_argument("--default-smoother", default="FDIC")
    ap.add_argument("--procs-per-run", type=int, default=1)
    ap.add_argument("--smoothers", default=None,
                    help="comma list restricting the smoother choices")
    ap.add_argument("--regions", default=None)
    ap.add_argument("--keep-functions", action="store_true",
                    help="keep controlDict function objects (a BC reads their output)")
    ap.add_argument("--shipped", default=None, help="SOLVER,SMOOTHER of the shipped setup")
    ap.add_argument("--space", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import GenerationStep, GenerationStrategy
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties

    case, out = Path(a.case), Path(a.out)
    n_procs = a.procs_per_run
    cpus = parse_cores(a.cores)
    # a slot = the cores of one run; serial runs keep the old "0".."7" labels
    cores = [",".join(cpus[i:i + n_procs]) for i in range(0, len(cpus) - n_procs + 1, n_procs)]
    k = len(cores)
    if k < 2:
        raise SystemExit("need at least 2 slots (1 default + 1 trial per batch)")
    run_kw = {"solver": a.solver, "field": a.field, "criterion": a.criterion,
              "n_procs": n_procs}
    if a.regions:
        run_kw["regions"] = a.regions.split(",")
    if a.keep_functions:
        run_kw["strip_functions"] = False
    global to_config
    parallel = n_procs > 1
    if a.space == "v2":
        sys.path.insert(0, str(HERE.parent / "tutorial_corpus"))
        import space_v2
        to_config = space_v2.to_config
        space = space_v2.search_space(parallel)
    else:
        space = copy.deepcopy(SEARCH_SPACE)
    sm = next(p for p in space if p["name"] == "smoother")
    if a.smoothers:
        allowed = a.smoothers.split(",")
        sm["values"] = [v for v in sm["values"] if v in allowed] + \
            [v for v in allowed if v not in sm["values"]]
    if a.default_smoother not in sm["values"]:
        sm["values"].append(a.default_smoother)
    allowed_sm = set(sm["values"])
    default_cfg = FullGamgConfig(smoother=a.default_smoother)
    anchors = [c for c in anchors_for(default_cfg) if c.smoother in allowed_sm]
    if a.space == "v2":
        anchors += space_v2.extra_anchors(a.default_smoother, parallel)
        default_trial = space_v2.default_trial(a.default_smoother, parallel)
        panel = space_v2.make_panel(8, 0, parallel)
        sm_vals = sorted(allowed_sm)
        for i, p in enumerate(panel):   # keep the panel inside a restricted smoother list
            if p["smoother"] not in allowed_sm:
                p["smoother"] = sm_vals[i % len(sm_vals)]
        pof = lambda c: space_v2.params_of(c, parallel)  # noqa: E731
    else:
        default_trial = {**DEFAULT_TRIAL, "smoother": a.default_smoother}
        panel = json.loads(Path(a.panel).read_text()) if a.panel else []
        panel = [p for p in panel if p["smoother"] in allowed_sm]
        pof = params_of
    batch_ref = to_config(default_trial)
    work = Path(f"/tmp/accelfoam_axb_{case.name}_{os.getpid()}")
    out.parent.mkdir(parents=True, exist_ok=True)

    prior = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    prior = [r for r in prior if r.get("case_name") == case.name]
    done_keys = {(r["phase"], r["trial_number"]) for r in prior}
    n_batch = max([r.get("batch", -1) for r in prior], default=-1) + 1

    def cost(r: dict) -> float | None:
        return r["p_solve_time"] if (r["ok"] and r["converged"] and r["p_solve_time"]) else None


    def run_batch(jobs: list[dict]) -> list[dict]:
        """jobs: dicts with cfg, phase, trial, params. Adds the in-batch
        default, runs everything concurrently (one core each), logs rows."""
        nonlocal n_batch
        jobs = [{"cfg": batch_ref, "phase": "batch_default", "trial": n_batch,
                 "params": default_trial}] + jobs
        assert len(jobs) <= k

        def one(slot_job):
            slot, j = slot_job
            r = run_case(case, work / f"b{n_batch}_{slot}", j["cfg"], cores=cores[slot],
                         timeout_s=a.timeout, **run_kw)
            return j, r

        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            results = list(ex.map(one, enumerate(jobs)))
        rows = []
        with open(out, "a") as fh:
            for slot, (j, r) in enumerate(results):
                d = dict(r.__dict__)
                d.update(case_name=case.name, phase=j["phase"], trial_number=j["trial"],
                         repeat=0, ax_params=j["params"], batch=n_batch, core=cores[slot],
                         n_concurrent=len(jobs), smoothers=sorted(allowed_sm))
                fh.write(json.dumps(d) + "\n")
                rows.append(d)
        ref = cost(rows[0])
        print(f"[batch {n_batch}] {len(jobs)} runs, default {ref}", flush=True)
        for d in rows[1:]:
            c = cost(d)
            rel = f"{c / ref:.3f}" if (c and ref) else "FAIL"
            print(f"   {d['phase']:10s} {d['trial_number']!s:>4s} rel={rel} steps={d['simple_iterations']} "
                  f"{d['config']['smoother']} c{d['config']['nCellsInCoarsestLevel']}", flush=True)
        n_batch += 1
        return rows

    # ---- 1. fixed jobs: anchors, noise, Ax default, panel ------------------
    fixed = [{"cfg": c, "phase": "anchor", "trial": i, "params": pof(c)}
             for i, c in enumerate(anchors)]
    fixed += [{"cfg": default_cfg, "phase": "noise", "trial": i, "params": default_trial}
              for i in range(a.noise)]
    # the anchors' in-space twins (search-space sweep caps), so the GP sees
    # those regions too; the shipped default's twin is the batch reference
    fixed += [{"cfg": to_config(pof(c)), "phase": "anchor_space", "trial": i,
               "params": pof(c)}
              for i, c in enumerate(anchors) if i > 0]
    fixed += [{"cfg": to_config(default_trial), "phase": "ax_default", "trial": 0,
               "params": default_trial}]
    fixed += [{"cfg": to_config(p), "phase": "panel", "trial": i, "params": p}
              for i, p in enumerate(panel)]
    if a.shipped:
        sys.path.insert(0, str(HERE.parent / "tutorial_corpus"))
        from shipped_config import ShippedConfig
        sv, sm_ = a.shipped.split(",")
        fixed += [{"cfg": ShippedConfig(solver=sv, smoother=None if sm_ == "none" else sm_),
                   "phase": "shipped", "trial": 0, "params": None}]
    todo = [j for j in fixed if (j["phase"], j["trial"]) not in done_keys]
    if prior:
        print(f"[{case.name}] RESUME: {len(prior)} rows, {len(todo)} fixed jobs left", flush=True)
    for i in range(0, len(todo), k - 1):
        run_batch(todo[i:i + k - 1])
    all_rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    all_rows = [r for r in all_rows if r.get("case_name") == case.name]
    a0 = [r for r in all_rows if r["phase"] == "anchor" and r["trial_number"] == 0]
    if not a0 or cost(a0[0]) is None:
        raise RuntimeError(f"{case}: shipped default did not complete")
    # failure score: BAD_MULTIPLE x the median shipped-default cost
    defaults = [c for r in all_rows if r["config_label"] == default_cfg.label() for c in [cost(r)] if c]
    d0 = statistics.median(defaults)
    bad = BAD_MULTIPLE * d0
    print(f"[{case.name}] default p-solve median {d0:.2f}s over {len(defaults)} runs", flush=True)

    # ---- 2. Ax ---------------------------------------------------------------
    observed = [r for r in all_rows if in_space(r)]
    n_sobol_done = sum(r["phase"] == "ax_sobol" for r in observed)
    n_bo_done = sum(r["phase"] == "ax_bo" for r in observed)
    sobol_left, bo_left = max(a.sobol - n_sobol_done, 0), max(a.bo - n_bo_done, 0)

    nodes = []
    if sobol_left:
        nodes.append(GenerationStep(generator=Generators.SOBOL, num_trials=sobol_left,
                                    max_parallelism=sobol_left))
    if bo_left:
        nodes.append(GenerationStep(generator=Generators.BO_MIXED, num_trials=bo_left,
                                    max_parallelism=k - 1))
    if not nodes:
        print("nothing left to optimise")
        return
    ax = AxClient(random_seed=a.seed, generation_strategy=GenerationStrategy(nodes=nodes),
                  verbose_logging=False)
    ax.create_experiment(name=f"{case.name}-gamg", parameters=space,
                         objectives={"p_solve_time": ObjectiveProperties(minimize=True)},
                         overwrite_existing_experiment=True)
    def observe(r: dict) -> None:
        if not in_space(r):
            return
        _, idx = ax.attach_trial(r["ax_params"])
        c = cost(r)
        ax.complete_trial(trial_index=idx, raw_data={"p_solve_time": bad if c is None else c})

    for r in observed:
        observe(r)
    print(f"[{case.name}] Ax: {len(observed)} in-space observations "
          f"({len(all_rows) - len(observed)} out-of-space runs not given to the GP), left sobol {sobol_left}, "
          f"bo {bo_left}, {k - 1} new + 1 default per batch", flush=True)

    n_sobol, n_bo = n_sobol_done, n_bo_done
    while n_sobol < a.sobol or n_bo < a.bo:
        want = min(k - 1, (a.sobol - n_sobol) if n_sobol < a.sobol else (a.bo - n_bo))
        trials, _ = ax.get_next_trials(max_trials=want)
        if not trials:
            raise RuntimeError("Ax returned no trials")
        jobs = []
        for idx, params in trials.items():
            if n_sobol < a.sobol:
                phase, n_sobol = "ax_sobol", n_sobol + 1
            else:
                phase, n_bo = "ax_bo", n_bo + 1
            jobs.append({"cfg": to_config(params), "phase": phase, "trial": idx,
                         "params": params})
        rows = run_batch(jobs)
        # all K results enter the GP before the next batch is generated
        for j, d in zip(jobs, rows[1:]):
            c = cost(d)
            ax.complete_trial(trial_index=j["trial"], raw_data={"p_solve_time": bad if c is None else c})
        observe(rows[0])  # the batch reference, an in-space point

    shutil.rmtree(work, ignore_errors=True)
    best_params, (means, _) = ax.get_best_parameters()
    ax.save_to_json_file(str(out.with_suffix(".ax.json")))
    print(json.dumps({"case": case.name, "default_p_solve": d0, "best_params": best_params,
                      "best_pred_rel": means["p_solve_time"] / d0}, indent=1), flush=True)


if __name__ == "__main__":
    main()
