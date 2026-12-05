"""
ax_campaign.py

Bayesian optimization of GAMG settings with Ax, following
https://github.com/JanisGeise/BayesOpt_solverSettings (run.py / execution.py,
commit 9839058, Jul 2025) -- which replaced the Optuna-TPE driver in
bo_campaign.py for the refinement study after TPE failed on pitzDaily 12k
(2026-10-02): it spent 109 of 110 guided trials on GaussSeidel and finished
at 1.08x default, while the plain-DIC ANCHOR sat at 0.62x. The anchors had
been measured but never shown to the optimizer.

Taken from the reference, unchanged in intent:
  - search space = the 6 parameters of its production configs
    (bo_cylinder2d.yaml, bo_OAT15_*.yaml) with the same bounds; every other
    entry of the GAMG dictionary is fixed. maxPre/PostSweeps are fixed at 10
    as in those configs, so nPre/nPostSweeps up to 10 actually take effect.
  - GenerationStrategy: SOBOL (10) then BO_MIXED (50), batch size 1.
  - the default configuration is ATTACHED as the first trial.
  - every trial is run n_repeat times; Ax gets (mean, SEM) -- the GP models
    the noise rather than chasing it.
  - a failed run scores a fixed bad value.

Kept from this project (see refinement_study/README.md):
  - executor: run_case.py (copy case, write fvSolution, run to
    residualControl convergence, OpenFOAM profiling);
  - objective: TOTAL pressure-solve time (fvMatrix::solve.p summed over the
    run), not total CPU time over a window: here the non-pressure 78% of the
    run carried no GAMG signal and drifted ~10% over a campaign;
  - a non-converged run counts as failed; bad value = 10 x the stock
    default's cost;
  - anchors + noise repeats + drift re-runs, all logged to the same JSONL.

Differences forced by Ax 1.3 (the reference predates it): Generators lives
in ax.adapter.registry (was ax.modelbridge.registry).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
from pathlib import Path

from gamg_config_full import FullGamgConfig
from run_case import run_case

# --- the reference's search space (bo_cylinder2d.yaml, optimization.gamg) ---
SEARCH_SPACE = [
    {"name": "nPreSweeps", "type": "range", "value_type": "int", "bounds": [0, 10]},
    {"name": "nPostSweeps", "type": "range", "value_type": "int", "bounds": [0, 10]},
    {"name": "nFinestSweeps", "type": "range", "value_type": "int", "bounds": [1, 10]},
    {"name": "nCellsInCoarsestLevel", "type": "range", "value_type": "int", "bounds": [2, 1000]},
    {"name": "smoother", "type": "choice", "value_type": "str", "is_ordered": False,
     "sort_values": False,
     "values": ["FDIC", "DIC", "DICGaussSeidel", "symGaussSeidel",
                "nonBlockingGaussSeidel", "GaussSeidel"]},
    {"name": "interpolateCorrection", "type": "choice", "value_type": "str",
     "is_ordered": False, "sort_values": False, "values": ["yes", "no"]},
]
# fixed entries, as in the reference configs (everything else: stock / case)
FIXED = {"maxPreSweeps": 10, "maxPostSweeps": 10}

# the stock default expressed in the search space (attached as trial 0)
DEFAULT_TRIAL = {"nPreSweeps": 0, "nPostSweeps": 2, "nFinestSweeps": 2,
                 "nCellsInCoarsestLevel": 10, "smoother": "GaussSeidel",
                 "interpolateCorrection": "no"}

ANCHORS = [
    FullGamgConfig(),                      # stock default: the denominator
    FullGamgConfig(smoother="DIC"),
    FullGamgConfig(smoother="FDIC"),
    FullGamgConfig(smoother="symGaussSeidel"),
    FullGamgConfig(smoother="DIC", nCellsInCoarsestLevel=100),
    FullGamgConfig(nCellsInCoarsestLevel=100),
]
BAD_MULTIPLE = 10.0


def anchors_for(default: FullGamgConfig) -> list[FullGamgConfig]:
    """ANCHORS with `default` first (it is the normalization denominator).
    For the stock default this is ANCHORS unchanged. For a case that ships
    another smoother (family_study: FDIC) the shipped config leads, stock
    GaussSeidel stays as an ordinary anchor, and a duplicate is dropped."""
    return [default] + [a for a in ANCHORS if a != default]


def make_panel(n: int, seed: int) -> list[dict]:
    """A fixed Latin-hypercube panel in SEARCH_SPACE, run on EVERY mesh so
    rank correlations between meshes compare the same configs (Ax samples
    a different set on each mesh). Ints stratified uniformly,
    nCellsInCoarsestLevel log-uniformly, categoricals cycled; seeded."""
    import random
    rng = random.Random(seed)
    cols = {}
    for p in SEARCH_SPACE:
        if p["type"] == "choice":
            col = [p["values"][i % len(p["values"])] for i in range(n)]
        elif p["name"] == "nCellsInCoarsestLevel":
            lo, hi = math.log(p["bounds"][0]), math.log(p["bounds"][1])
            col = [round(math.exp(lo + (i + rng.random()) / n * (hi - lo))) for i in range(n)]
        else:
            lo, hi = p["bounds"]
            col = [min(hi, lo + int((i + rng.random()) / n * (hi - lo + 1))) for i in range(n)]
        rng.shuffle(col)
        cols[p["name"]] = col
    return [{k: cols[k][i] for k in cols} for i in range(n)]


def to_config(params: dict) -> FullGamgConfig:
    kw = dict(params)
    kw["interpolateCorrection"] = kw["interpolateCorrection"] == "yes"
    return FullGamgConfig(**kw, **FIXED)


def run_campaign(case: Path, out: Path, cores: str, n_sobol: int, n_bo: int,
                 n_repeat: int, n_noise: int, drift_every: int, seed: int,
                 timeout_s: int, panel: list[dict] | None = None,
                 solver: str = "simpleFoam", field: str = "p",
                 criterion: str = "residualControl",
                 default_smoother: str = "GaussSeidel") -> dict:
    import torch
    torch.set_num_threads(1)  # GP fits stay on this campaign's core
    from ax.adapter.registry import Generators
    from ax.generation_strategy.generation_strategy import (GenerationStep,
                                                            GenerationStrategy)
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties

    anchors = anchors_for(FullGamgConfig(smoother=default_smoother))
    default_trial = {**DEFAULT_TRIAL, "smoother": default_smoother}
    work = Path(f"/tmp/accelfoam_ax_{case.name}_{os.getpid()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out, "a")

    def run(cfg: FullGamgConfig, phase: str, trial: int | None, rep: int | None,
            params: dict | None = None):
        r = run_case(case, work / f"{phase}_{trial}_{rep}", cfg, cores=cores,
                     timeout_s=timeout_s, solver=solver, field=field,
                     criterion=criterion)
        d = dict(r.__dict__)
        d.update(case_name=case.name, phase=phase, trial_number=trial, repeat=rep,
                 ax_params=params)
        fh.write(json.dumps(d) + "\n")
        fh.flush()
        ok = r.ok and r.converged and r.p_solve_time
        return r.p_solve_time if ok else None

    # ---- RESUME: reuse everything already measured for this case ---------
    # (added 2026-10-02 night: campaigns had to be restarted after their
    # drivers were found thread-thrashing -- 52 torch threads pinned to one
    # core made each Ax step take 4-20 min instead of ~11 s. A restart must
    # not throw away hours of measured runs.)
    prior = []
    if out.exists():
        prior = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        prior = [r for r in prior if r.get("case_name") == case.name]

    def cost(r: dict) -> float | None:
        return r["p_solve_time"] if (r["ok"] and r["converged"] and r["p_solve_time"]) else None

    done_anchor = {r["trial_number"] for r in prior if r["phase"] == "anchor"}
    done_noise = {r["trial_number"] for r in prior if r["phase"] == "noise"}
    defaults = [c for r in prior
                if (r["phase"] == "anchor" and r["trial_number"] == 0) or r["phase"] == "noise"
                for c in [cost(r)] if c]
    if prior:
        print(f"[{case.name}] RESUME: {len(prior)} prior rows", flush=True)
    a0 = [r for r in prior if r["phase"] == "anchor" and r["trial_number"] == 0]
    if a0 and cost(a0[0]) is None:
        raise RuntimeError(f"{case}: stock default did not converge")

    # ---- anchors + noise floor (stock default first: the denominator) ----
    for i, cfg in enumerate(anchors):
        if i in done_anchor:
            continue
        c = run(cfg, "anchor", i, 0)
        print(f"  anchor {i}: {cfg.smoother:15s} c{cfg.nCellsInCoarsestLevel:<4d} {c}", flush=True)
        if i == 0:
            if c is None:
                raise RuntimeError(f"{case}: stock default did not converge")
            defaults.append(c)
    for k in range(n_noise):
        if k in done_noise:
            continue
        c = run(anchors[0], "noise", k, 0)
        if c:
            defaults.append(c)
    d0 = statistics.median(defaults)
    bad = BAD_MULTIPLE * d0
    print(f"[{case.name}] default p-solve {d0:.3f}s over {len(defaults)} runs", flush=True)

    # prior Ax trials, in the order they were run, one value per trial
    prior_trials: list[tuple[str, dict, float]] = []
    seen: dict = {}
    for r in prior:
        if r.get("ax_params") and r["phase"] in ("ax_default", "panel", "ax_sobol", "ax_bo"):
            key = (r["phase"], r["trial_number"])
            if key not in seen:
                seen[key] = (r["phase"], r["ax_params"], [])
                prior_trials.append(seen[key])
            c = cost(r)
            seen[key][2].append(bad if c is None else c)
    n_prior = {ph: sum(t[0] == ph for t in prior_trials)
               for ph in ("ax_default", "panel", "ax_sobol", "ax_bo")}
    sobol_left = max(n_sobol - n_prior["ax_sobol"], 0)
    bo_left = max(n_bo - n_prior["ax_bo"], 0)

    # ---- Ax, as in the reference run.py ----
    # Generation nodes cover only what is LEFT: trials attached from a
    # previous run do not count toward a node's num_trials. Ax rejects
    # num_trials=0, hence nodes are only added when needed, and a
    # placeholder Sobol(1) for replicate meshes (0 Sobol / 0 BO) -- the loop
    # below never asks for a trial in that case.
    nodes = []
    if sobol_left:
        nodes.append(GenerationStep(generator=Generators.SOBOL, num_trials=sobol_left,
                                    max_parallelism=sobol_left))
    if bo_left:
        nodes.append(GenerationStep(generator=Generators.BO_MIXED, num_trials=bo_left,
                                    max_parallelism=1))
    if not nodes:
        nodes.append(GenerationStep(generator=Generators.SOBOL, num_trials=1,
                                    max_parallelism=1))
    gs = GenerationStrategy(nodes=nodes)  # "steps=" in Ax < 1.x (the reference)
    ax = AxClient(random_seed=seed, generation_strategy=gs, verbose_logging=False)
    ax.create_experiment(name=f"{case.name}-gamg", parameters=SEARCH_SPACE,
                         objectives={"p_solve_time": ObjectiveProperties(minimize=True)},
                         overwrite_existing_experiment=True)
    for phase, params, vals in prior_trials:
        _, idx = ax.attach_trial(params)
        ax.complete_trial(trial_index=idx, raw_data={"p_solve_time": statistics.fmean(vals)})
    if prior_trials:
        print(f"[{case.name}] re-attached {len(prior_trials)} trials {n_prior}; "
              f"left: sobol {sobol_left}, bo {bo_left}", flush=True)

    def evaluate(idx: int, params: dict, phase: str) -> None:
        vals = []
        for rep in range(n_repeat):
            c = run(to_config(params), phase, idx, rep, params)
            vals.append(bad if c is None else c)
        mean = statistics.fmean(vals)
        if len(vals) > 1:
            sem = statistics.stdev(vals) / math.sqrt(len(vals))
            ax.complete_trial(trial_index=idx, raw_data={"p_solve_time": (mean, sem)})
        else:  # one repeat: no SEM; Ax/BoTorch infers the noise level
            sem = 0.0
            ax.complete_trial(trial_index=idx, raw_data={"p_solve_time": mean})
        print(f"  {phase} {idx:3d}: {params['smoother']:22s} pre{params['nPreSweeps']} "
              f"post{params['nPostSweeps']} fin{params['nFinestSweeps']} "
              f"c{params['nCellsInCoarsestLevel']:<4d} interp={params['interpolateCorrection']:3s} "
              f"rel={mean / d0:.3f} +- {sem / d0:.3f}", flush=True)

    if not n_prior["ax_default"]:
        params, idx = ax.attach_trial(default_trial)
        evaluate(idx, params, "ax_default")
    # the common panel is in-space, so it is also handed to Ax as known
    # trials: measured information should never be withheld from the
    # optimizer (the TPE failure this script replaced was exactly that).
    # The panel runs in a fixed order, so the first n_prior entries are done.
    for k, pp in enumerate(panel or []):
        if k < n_prior["panel"]:
            continue
        params, idx = ax.attach_trial(pp)
        evaluate(idx, params, "panel")
    done = n_prior["ax_sobol"] + n_prior["ax_bo"]
    while done < n_sobol + n_bo:
        params, idx = ax.get_next_trial()
        phase = "ax_sobol" if done < n_sobol else "ax_bo"
        evaluate(idx, params, phase)
        done += 1
        if drift_every and done % drift_every == 0:
            run(anchors[0], "drift", done, 0)

    fh.close()
    shutil.rmtree(work, ignore_errors=True)
    best_params, (means, _) = ax.get_best_parameters()
    ax.save_to_json_file(str(out.with_suffix(".ax.json")))
    summary = {"case": case.name, "default_p_solve": d0, "best_params": best_params,
               "best_pred_rel": means["p_solve_time"] / d0}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--cores")
    ap.add_argument("--sobol", type=int, default=10)
    ap.add_argument("--bo", type=int, default=50)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--noise", type=int, default=4)
    ap.add_argument("--drift-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--panel", default=None, help="panel JSON (list of param dicts)")
    ap.add_argument("--solver", default="simpleFoam")
    ap.add_argument("--field", default="p", help="pressure field: p, or p_rgh")
    ap.add_argument("--criterion", default="residualControl",
                    choices=["residualControl", "endTime"],
                    help="steady: residualControl convergence; transient: reach endTime")
    ap.add_argument("--default-smoother", default="GaussSeidel",
                    help="smoother of the denominator config (the case's shipped one)")
    ap.add_argument("--write-panel", type=int, default=0,
                    help="write a panel of N configs to --panel and exit")
    a = ap.parse_args()
    if a.write_panel:
        Path(a.panel).write_text(json.dumps(make_panel(a.write_panel, a.seed), indent=1))
        return
    panel = json.loads(Path(a.panel).read_text()) if a.panel else None
    run_campaign(Path(a.case), Path(a.out), a.cores, a.sobol, a.bo, a.repeat,
                 a.noise, a.drift_every, a.seed, a.timeout, panel,
                 solver=a.solver, field=a.field, criterion=a.criterion,
                 default_smoother=a.default_smoother)


if __name__ == "__main__":
    main()
